# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.

"""Streaming VAE inference, including PS-VAE groups and staged I2V encoding."""

import time

import torch
import torch.distributed as dist

from movieroll.commons.offload import get_gpu_memory
from movieroll.commons.parallel_states import initialize_vae_parallel_group, nccl_info
from movieroll.commons.vram_policy import plan_vae_decode
from movieroll.models.autoencoders.streaming_decode import StreamingChunkDecoder
from movieroll.models.autoencoders.streaming_vae import decode_latent_chunks_streaming, resolve_streaming_decode_chunk_size
from movieroll.models.autoencoders.vae_loader import load_vae
from movieroll.utils.file_utils import save_sample
from movieroll.utils.image_condition import encode_input_image
from movieroll.utils.streaming_video_writer import FragmentedMP4Writer
from movieroll.utils.torch_utils import PRECISION_TO_TYPE


def encode_i2v_anchors(args, device, logger, images, sample_sizes):
    """Keep only the encoder on device and return CPU latents for the rollout."""
    vae, *_ = load_vae(args.vae_precision, args.vae_path, logger=logger, device="cpu", streaming=True)
    vae.decoder = None
    vae.to(device)
    vae.disable_spatial_tiling()
    return [
        encode_input_image(vae, args.vae_precision, device, image, *size).cpu()
        for image, size in zip(images, sample_sizes, strict=True)
    ]


def prepare_vae_parallel_group(args, device):
    """Create and validate groups collectively before ranks decide whether to load a decoder."""
    vae_group = initialize_vae_parallel_group(args.vae_parallel_mode, args.vae_parallel_ranks)
    if args.vae_parallel_mode == "none":
        return
    if nccl_info.sp_size > 1:
        sp_ranks = set(dist.get_process_group_ranks(nccl_info.sp_group))
    else:
        sp_ranks = {dist.get_rank()}
    ok = torch.tensor(
        [int(vae_group is None or set(nccl_info.vae_group_ranks) <= sp_ranks)], device=device
    )
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise ValueError(
            f"--vae-parallel-ranks {args.vae_parallel_ranks!r}: every VAE group must live inside one sp group"
        )


def setup_vae_parallel_decode(args, vae, logger):
    """Attach the prevalidated group locally. Nonparticipants may have no decoder at all."""
    if args.vae_parallel_mode == "none":
        return
    if nccl_info.vae_group is not None:
        if not callable(getattr(vae, "enable_parallel_decode", None)):
            raise ValueError(f"--vae-parallel-mode {args.vae_parallel_mode} requires the streaming VAE")
        vae.enable_parallel_decode(nccl_info.vae_group)
    logger.info(
        f"PS-VAE parallel decode: mode={args.vae_parallel_mode}, group ranks={nccl_info.vae_group_ranks}"
    )


def configure_streaming_vae_chunk_size(args, vae, device, logger):
    if args.sampling_mode != "distilled" or args.vae_stream_decode_max_chunk_size_override is not None:
        return

    vram = args.effective_vram_bytes
    group = vae.parallel_decode_group
    if group is not None:
        # All PS-VAE ranks must decode identical temporal slices. Use the smallest GPU
        # budget in the group and keep the single-GPU cap even when rows are sharded.
        group_vram = torch.tensor(vram, dtype=torch.int64, device=device)
        dist.all_reduce(group_vram, op=dist.ReduceOp.MIN, group=group)
        vram = group_vram.item()

    requested = args.vae_stream_decode_max_chunk_size
    resolved = resolve_streaming_decode_chunk_size(requested, device, available_vram_bytes=vram)
    if resolved != requested:
        args.vae_stream_decode_max_chunk_size = resolved
        scope = "smallest GPU in the PS-VAE group" if group is not None else "GPU"
        logger.info(
            f"Distilled VAE decode chunk size lowered from {requested} to {resolved} latent frames "
            f"based on a {vram / (1 << 30):.2f} GiB VRAM budget for the {scope}. "
            "Use --vae-stream-decode-max-chunk-size to override."
        )


def load_decode_vae(args, device, logger, *, load_device, sample_sizes, decode_only: bool = False):
    decoder_only = decode_only and torch.device(load_device).type != "cpu"
    vram = get_gpu_memory(device)
    free = torch.cuda.mem_get_info(device)[0] if args.enable_offloading else None
    vae, *_ = load_vae(args.vae_precision, args.vae_path, logger=logger,
                       device="cpu" if decoder_only else load_device, streaming=True)
    if decoder_only:
        vae.encoder = None
        vae.decoder.to(load_device)
    plan = plan_vae_decode(
        args, vram_bytes=vram, free_bytes=free, decoder_only=decoder_only,
        sample_sizes=sample_sizes,
        temporal_factor=vae.ffactor_temporal, max_cache_frames=vae.streaming_max_attention_cache_frames,
    )
    fast = plan.fast_chunk_size is not None and vae.enable_fast_decode(
        conv_mode=args.vae_conv_mode, low_memory=plan.low_memory,
    )
    args.enable_vae_spatial_tiling = not fast and plan.fallback_tiling
    if fast:
        args.vae_stream_decode_max_chunk_size = plan.chunk_size_for(vae._decode_kernels.mode)
        if plan.low_memory:
            torch.cuda.empty_cache()
        logger.info(f"Fused FP16 streaming VAE, conv={vae._decode_kernels.mode}, "
                    f"chunk size {args.vae_stream_decode_max_chunk_size}")
    elif plan.fallback_cache_frames is not None:
        vae.configure_streaming_attention(latent_frames=plan.fallback_cache_frames)
    vae.enable_streaming_spatial_tiling(args.enable_vae_spatial_tiling)
    setup_vae_parallel_decode(args, vae, logger)
    if not fast:
        configure_streaming_vae_chunk_size(args, vae, device, logger)
        logger.info(f"Streaming VAE spatial tiling: {args.enable_vae_spatial_tiling}")
    return vae


def streaming_decode_and_save(args, vae, device, latents, save_path, logger):
    """Decode on all participating ranks. Only the rank with a save path writes the result."""
    if not isinstance(device, torch.device):
        device = torch.device("cuda", int(device))
    vae_dtype = PRECISION_TO_TYPE[str(args.vae_precision)]
    max_chunk_size = int(args.vae_stream_decode_max_chunk_size or 0)
    if args.output_type == "video" and latents.shape[2] > 1:
        start = time.perf_counter()
        writer = None
        try:
            with StreamingChunkDecoder(
                vae, vae_dtype=vae_dtype, device=device, max_chunk_size=max_chunk_size,
            ) as decoder:
                for pixel_chunk in decoder.iter_decode(latents.cpu()):
                    if save_path is None:
                        continue
                    if writer is None:
                        height, width = pixel_chunk.shape[-2:]
                        writer = FragmentedMP4Writer(save_path, (width, height), fps=args.video_fps, async_write=True)
                    writer.write_chunk(pixel_chunk)
            if writer is not None:
                writer.close()
                logger.info(f"VAE decode and MP4 took {time.perf_counter() - start:.3f} s")
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        return

    latents = latents.to(device, dtype=vae_dtype)
    scaling_factor = getattr(vae.config, "scaling_factor", None)
    if scaling_factor is None or float(scaling_factor) == 0.0:
        raise RuntimeError("streaming decode requires a non-zero VAE scaling_factor")
    latents = latents / float(scaling_factor)
    shift_factor = getattr(vae.config, "shift_factor", None)
    if shift_factor is not None:
        latents = latents + float(shift_factor)
    if not callable(getattr(vae, "clear_cache", None)):
        raise TypeError("streaming decode requires the streaming VAE")

    latent_chunks = (
        (latents,)
        if max_chunk_size <= 0
        else latents.split(max_chunk_size, dim=2)
    )
    decoded_chunks = decode_latent_chunks_streaming(vae, latent_chunks, vae_dtype=vae_dtype, device=device)
    if save_path is None:
        return
    video = torch.cat(decoded_chunks, dim=2)
    video = (video / 2 + 0.5).clamp(0, 1).cpu().float()
    save_sample(args, video, save_path)
