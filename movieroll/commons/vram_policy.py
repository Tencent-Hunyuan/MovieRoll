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

"""Memory budgets for inference. Planners read configuration and device snapshots without mutating them."""

import ctypes
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
from packaging.version import Version

from movieroll.commons.constants import DISTILLED_480P_SIZE, DISTILLED_54_SPEC
from movieroll.commons.offload import get_gpu_memory

_GIB = 1 << 30
OFFLOAD_AUTO_VRAM_GIB = 48
GROUP_OFFLOAD_AUTO_VRAM_GIB = 36
KV_CACHE_OFFLOAD_AUTO_VRAM_GIB = 28
LOW_VRAM_GIB = 20
MAX_FAST_VIDEO_LENGTH = 1441
ROLLOUT_CAP_8GB_BYTES = 6 << 30
PLAYBACK_VRAM_ERROR = (
    "--stream-playback keeps the DiT and full VAE resident simultaneously and requires at least 12 GB of VRAM. "
    "Disable --stream-playback on 8 GB GPUs."
)


@dataclass(frozen=True)
class VRAMPreset:
    tier: int | None
    offload: bool
    group_offload: bool
    kv_placement: str
    use_stream: bool
    vae_spatial_tiling: bool


VRAM_PRESETS = {
    "8gb": VRAMPreset(8, True, True, "CPU", False, True),
    "12gb": VRAMPreset(12, True, True, "CPU", False, True),
    "16gb": VRAMPreset(16, True, True, "CPU", False, True),
    "24gb": VRAMPreset(24, True, True, "hybrid", True, False),
    "32gb": VRAMPreset(32, True, True, "GPU", True, False),
    "off": VRAMPreset(None, False, False, "GPU", True, False),
}


@dataclass(frozen=True)
class VRAMPolicy:
    effective_vram_bytes: int
    consumer_tier: int | None
    enable_offloading: bool
    enable_group_offloading: bool
    kv_placement: str
    enable_vae_spatial_tiling: bool
    staged: bool
    use_stream: bool


def auto_preset(vram_bytes):
    gib = vram_bytes / _GIB
    if gib < 10:
        return VRAM_PRESETS["8gb"]
    if gib < 14:
        return VRAM_PRESETS["12gb"]
    if gib < LOW_VRAM_GIB:
        return VRAM_PRESETS["16gb"]
    if gib < KV_CACHE_OFFLOAD_AUTO_VRAM_GIB:
        return VRAM_PRESETS["24gb"]
    if gib < GROUP_OFFLOAD_AUTO_VRAM_GIB:
        return VRAM_PRESETS["32gb"]
    return replace(VRAM_PRESETS["off"], offload=gib <= OFFLOAD_AUTO_VRAM_GIB)


def _resolve_offloading(offload, group_offload, *, use_fsdp, preset):
    if offload == "false" and group_offload == "true":
        raise ValueError("--group-offload true conflicts with --offload false")
    if use_fsdp:
        if "true" in (offload, group_offload):
            raise ValueError("--offload true and --group-offload true require disabling FSDP, "
                             "which already shards weights across GPUs")
        return False, False

    group = preset.group_offload if group_offload == "auto" else group_offload == "true"
    enabled = (preset.offload or group) if offload == "auto" else offload == "true"
    return enabled, enabled and group


def resolve_vram_policy(args, *, vram_bytes, world_size, use_fsdp):
    """INT8 keeps a full model per rank even under sequence parallelism. Budget each GPU separately."""
    eligible = args.sampling_mode == "distilled" and (world_size == 1 or args.int8)
    if args.vram_mode == "auto":
        preset = auto_preset(vram_bytes) if eligible else VRAM_PRESETS["off"]
        if world_size > 1 and preset.tier in (8, 12):
            # Skip single-GPU DiT tuning but retain per-rank KV offload and VAE tiling.
            preset = replace(preset, tier=None)
    else:
        preset = VRAM_PRESETS[args.vram_mode]
        # A tier is a nominal budget. "off" has no tier: keep the measured capacity so big cards stay un-tiled.
        if preset.tier is not None:
            vram_bytes = preset.tier * _GIB

    if preset.tier == 8 and args.stream_playback:
        raise ValueError(PLAYBACK_VRAM_ERROR)
    offload, group = _resolve_offloading(args.offload, args.group_offload, use_fsdp=use_fsdp, preset=preset)
    placement = preset.kv_placement
    if args.kv_cache_offload == "false":
        placement = "GPU"
    elif args.kv_cache_offload == "true" and placement == "GPU":
        placement = "hybrid" if preset.tier else "CPU"
    tiling = preset.vae_spatial_tiling if args.vae_spatial_tiling == "auto" else args.vae_spatial_tiling == "true"
    tiling = tiling and args.sampling_mode == "distilled" and args.vae_parallel_mode == "none"
    return VRAMPolicy(vram_bytes, preset.tier, offload, group, placement, tiling, eligible and offload, preset.use_stream)


_BF16_MIN_FREE_GIB = {16: 14, 24: 21, 32: 29}
_BF16_BLOCKS = {16: 12, 24: 29, 32: 36}
_INT8_MIN_FREE_GIB = {12: 10.5, 16: 14, 24: 21, 32: 28}
_INT8_BLOCKS = {12: 1, 16: 16, 24: 32, 32: 44}
_INT8_FOLDED_BLOCKS = {12: 8, 16: 48, 24: 54, 32: 54}
_INT8_SHORT_BLOCKS = {12: 24, 16: 42, 24: 54, 32: 54}
_INT8_SHORT_FOLDED_BLOCKS = {12: 48, 16: 54, 24: 54, 32: 54}


def plan_resident_blocks(args, *, free_bytes, model_spec, sink_chunks, recent_chunks, adaln_rank,
                         event_counts, has_images, kernels_available):
    """Reserve rollout, KV and streaming workspace for the measured 480p model layout."""
    tier = args.consumer_tier
    min_free = _INT8_MIN_FREE_GIB if args.int8 else _BF16_MIN_FREE_GIB
    if tier not in min_free or args.stream_playback or args.kv_cache_offload != "auto":
        return 0
    if args.master_weight_type != "bf16" or args.precision != "bf16" or model_spec != DISTILLED_54_SPEC:
        return 0
    if (args.i2v_size_from_image and has_images) or (args.height, args.width) != DISTILLED_480P_SIZE:
        return 0
    if args.video_length > MAX_FAST_VIDEO_LENGTH or args.full_history_block_num > 6:
        return 0
    if (args.chunk_size, args.window_size, sink_chunks, recent_chunks) != (4, 5, 1, 1):
        return 0
    if not args.kv_recompute_enabled or args.kv_recompute_threshold > 18 or args.kv_recompute_recent_k > 3:
        return 0
    if any(1 + count + args.kv_recompute_recent_k > args.kv_recompute_threshold for count in event_counts):
        return 0

    free_gib = free_bytes / _GIB
    if args.int8 and tier == 16 and free_gib < min_free[16]:
        tier = 12
    if free_gib < min_free[tier]:
        return 0
    if not args.int8:
        return _BF16_BLOCKS[tier] if kernels_available else 0

    folded = adaln_rank is not None and adaln_rank <= 128
    if args.video_length <= 81 and all(count == 1 for count in event_counts):
        return _INT8_SHORT_FOLDED_BLOCKS[tier] if folded else _INT8_SHORT_BLOCKS[tier]
    return _INT8_FOLDED_BLOCKS[tier] if folded else _INT8_BLOCKS[tier]


@dataclass(frozen=True)
class VAEDecodePlan:
    tier: int | None
    fast_chunk_size: int | None
    fallback_tiling: bool
    fallback_cache_frames: int | None

    @property
    def low_memory(self):
        return self.tier == 8

    def chunk_size_for(self, conv_mode):
        # The actual convolution mode is known only after the decoder's kernel probe.
        if self.low_memory or (self.tier == 16 and conv_mode != "fp8"):
            return 1
        return self.fast_chunk_size


def plan_vae_decode(args, *, vram_bytes, free_bytes, decoder_only, sample_sizes, temporal_factor, max_cache_frames):
    """Plan fused decode and the fallback if the VAE's hardware or kernel probe fails."""
    tier = args.consumer_tier
    tiling = args.enable_vae_spatial_tiling
    cache_frames = None
    if tier == 8 and tiling:
        frames = (args.video_length - 1) // temporal_factor + 1
        cache_frames = min(frames, max_cache_frames) if max_cache_frames is not None else frames

    fallback = VAEDecodePlan(tier, None, tiling, cache_frames)
    if args.sampling_mode != "distilled" or args.sp_size != 1 or args.vae_parallel_mode != "none":
        return fallback
    if args.vae_spatial_tiling == "true" or args.stream_playback or args.vae_precision != "fp16":
        return fallback

    limit = 2
    if args.enable_offloading:
        budget = min(vram_bytes, args.effective_vram_bytes)
        min_free = (10.7 if decoder_only else 11.5) * _GIB
        if not (decoder_only and tier == 8) and (budget < 11 * _GIB or free_bytes < min_free):
            return fallback
        if min(budget, free_bytes) < 14 * _GIB:
            limit = 1
    elif vram_bytes < 64 * _GIB:
        return fallback

    override = args.vae_stream_decode_max_chunk_size_override
    if args.video_length > MAX_FAST_VIDEO_LENGTH or (override is not None and not 1 <= override <= limit):
        return fallback
    if any(size != DISTILLED_480P_SIZE for size in sample_sizes):
        return fallback
    requested = int(args.vae_stream_decode_max_chunk_size)
    return replace(fallback, fast_chunk_size=min(requested, limit) if requested > 0 else limit)


def torch_version_at_least(major: int, minor: int) -> bool:
    return Version(torch.__version__).release[:2] >= (major, minor)


def configure_consumer_allocator(tier):
    """Reuse growing workspaces and avoid power-of-two rounding of large pinned KV slots."""
    if not tier or os.name == "nt" or os.getenv("PYTORCH_ALLOC_CONF") or os.getenv("PYTORCH_CUDA_ALLOC_CONF"):
        return
    configure = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if not callable(configure):
        return
    settings = "expandable_segments:True"
    if torch_version_at_least(2, 14):
        settings += ",pinned_max_round_threshold_mb:32"
    try:
        configure(settings)
    except RuntimeError as exc:
        logging.getLogger(__name__).warning(f"Could not configure the CUDA allocator: {exc}")


def needs_pinned_block_staging(tier, available_ram_bytes):
    if tier not in (8, 12, 16, 24):
        return False
    return not torch_version_at_least(2, 14) or (tier <= 16 and available_ram_bytes < 32 * _GIB)


def trim_host_heap():
    """Release free glibc pages from the checkpoint before pinning the KV history."""
    if os.name == "posix":
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if callable(trim):
            trim(0)


@contextmanager
def rollout_memory_guard(device, *, enabled, cap_bytes=ROLLOUT_CAP_8GB_BYTES):
    """Leave space for CUDA and the display while KV windows grow, then restore the caller's cap."""
    total = get_gpu_memory(device) if enabled else 0
    if total <= 0:
        yield
        return
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    try:
        torch.cuda.set_per_process_memory_fraction(min(fraction, cap_bytes / total), device)
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(fraction, device)
