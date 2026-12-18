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

"""Chunk-by-chunk VAE decoding for streaming playback.

`decode_latent_chunks_streaming` clears the VAE stream cache before and after its own run, so it decodes a whole
video and cannot be fed one chunk at a time. This holds the same decode call but owns the cache lifetime, which
is what lets a chunk be decoded as soon as the rollout finalizes it.
"""

from contextlib import ExitStack

import torch

from movieroll.commons.offload import auto_offload_model
from movieroll.utils.streaming_video_writer import FragmentedMP4Writer
from movieroll.utils.torch_utils import PRECISION_TO_TYPE


class StreamingChunkDecoder:
    """Decode latent chunks one at a time, keeping the VAE stream cache alive between them."""

    def __init__(self, vae, *, vae_dtype: torch.dtype, device, max_chunk_size: int = 0):
        self.vae = vae
        self.vae_dtype = vae_dtype
        self.max_chunk_size = int(max_chunk_size)
        # `sample_validation` hands over the int index of the current device, callers may pass "cuda" or "cpu".
        if isinstance(device, torch.device):
            self.device = device
        elif isinstance(device, int):
            self.device = torch.device("cuda", device)
        else:
            self.device = torch.device(device)
        scaling_factor = getattr(vae.config, "scaling_factor", None)
        if scaling_factor is None or float(scaling_factor) == 0.0:
            raise RuntimeError("streaming decode requires a non-zero VAE scaling_factor")
        self.scaling_factor = float(scaling_factor)
        shift_factor = getattr(vae.config, "shift_factor", None)
        self.shift_factor = None if shift_factor is None else float(shift_factor)
        if not callable(getattr(vae, "clear_cache", None)):
            raise TypeError("streaming decode requires the streaming VAE")
        self._opened = False
        self.chunks_decoded = 0

    def open(self):
        """Clear the cache once, so the first chunk starts a fresh stream."""
        if not self._opened:
            self.vae.clear_cache()
            self._opened = True
        return self

    def iter_decode(self, latent_chunk):
        """Unscale and decode one latent chunk in `max_chunk_size` slices, yielding CPU tensors."""
        self.open()
        if self.max_chunk_size > 0 and latent_chunk.shape[2] > self.max_chunk_size:
            sub_chunks = latent_chunk.split(self.max_chunk_size, dim=2)
        else:
            sub_chunks = (latent_chunk,)
        autocast_enabled = self.device.type == "cuda" and self.vae_dtype != torch.float32
        completed = False
        try:
            for sub_chunk in sub_chunks:
                if not self._opened:
                    raise RuntimeError("StreamingChunkDecoder was closed mid-iteration")
                latents = sub_chunk.to(self.device, dtype=self.vae_dtype) / self.scaling_factor
                if self.shift_factor is not None:
                    latents = latents + self.shift_factor
                with torch.no_grad(), torch.autocast(
                    device_type=self.device.type,
                    dtype=self.vae_dtype,
                    enabled=autocast_enabled,
                ):
                    pixel_chunk = self.vae.decode(latents, return_dict=False, streaming_mode=True)[0]
                yield pixel_chunk.cpu()
            self.chunks_decoded += 1
            completed = True
        finally:
            if not completed:
                self.close()

    def decode(self, latent_chunk):
        """Unscale and decode one latent chunk; returns a `[B, C, T, H, W]` tensor on the CPU."""
        pieces = list(self.iter_decode(latent_chunk))
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)

    def close(self):
        """Drop the cache, so the next stream starts clean."""
        if self._opened:
            self.vae.clear_cache()
            self._opened = False

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class StreamPlayback:
    """Decode and write each finalized chunk, so the file plays while the rollout continues."""

    def __init__(self, args, vae, device, width, height, save_path):
        self.path = save_path
        self._cleanup = ExitStack()
        self._offload = args.enable_offloading
        self._decoder = StreamingChunkDecoder(
            vae,
            vae_dtype=PRECISION_TO_TYPE[str(args.vae_precision)],
            device=device,
            max_chunk_size=int(args.vae_stream_decode_max_chunk_size or 0),
        )
        self._writer = FragmentedMP4Writer(save_path, (width, height), fps=args.video_fps)
        self.fragmented_path = self._writer.fragmented_path

    @property
    def frames_written(self):
        return self._writer.frames_written

    def on_chunk(self, chunk_index, latent_chunk):
        if self._offload:
            self._cleanup.enter_context(auto_offload_model(self._decoder.vae, self._decoder.device))
            self._offload = False
        for pixel_chunk in self._decoder.iter_decode(latent_chunk):
            self._writer.write_chunk(pixel_chunk)

    def _release_decoder(self):
        with self._cleanup:
            self._decoder.close()

    def close(self):
        try:
            self._writer.close()
        finally:
            self._release_decoder()

    def abort(self):
        try:
            self._release_decoder()
        finally:
            self._writer.abort()
