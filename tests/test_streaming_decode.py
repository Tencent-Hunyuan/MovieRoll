"""Unit tests for `movieroll.models.autoencoders.streaming_decode`.

Streaming playback needs to decode one chunk at a time while keeping the VAE's stream cache alive.
`decode_latent_chunks_streaming` cannot do that: it clears the cache before and after its own run, so calling it
per chunk would restart the stream every time. These tests use a fake VAE to pin the cache lifetime and the latent
unscaling, which is the part that would silently produce wrong colours if it diverged from the batch path.

CPU only, no checkpoints.
"""

import pytest
import torch

from movieroll.models.autoencoders.streaming_decode import StreamingChunkDecoder

SCALING_FACTOR = 0.476986


class _Config:
    scaling_factor = SCALING_FACTOR
    shift_factor = None


class _ShiftedConfig:
    scaling_factor = SCALING_FACTOR
    shift_factor = 0.25


class _FakeVae:
    """Records cache clears and echoes the latents it was handed."""

    def __init__(self, config=None):
        self.config = config or _Config()
        self.clears = 0
        self.decoded = []

    def clear_cache(self):
        self.clears += 1

    def decode(self, latents, return_dict=True, streaming_mode=False):
        assert return_dict is False
        assert streaming_mode is True, "the stream cache only advances in streaming mode"
        self.decoded.append(latents.clone())
        return (latents,)


def _chunk(frames=2, value=1.0):
    return torch.full((1, 32, frames, 4, 4), value, dtype=torch.float32)


def test_cache_is_cleared_once_on_open_and_once_on_close():
    vae = _FakeVae()
    decoder = StreamingChunkDecoder(vae, vae_dtype=torch.float32, device="cpu")
    with decoder:
        decoder.decode(_chunk())
        decoder.decode(_chunk())
        assert vae.clears == 1, "the stream must not restart between chunks"
    assert vae.clears == 2, "the stream must be dropped when the last chunk is written"


def test_decode_undoes_the_vae_scaling():
    vae = _FakeVae()
    decoder = StreamingChunkDecoder(vae, vae_dtype=torch.float32, device="cpu")
    raw = _chunk(value=SCALING_FACTOR * 3.0)
    decoder.decode(raw)
    assert torch.allclose(vae.decoded[0], torch.full_like(raw, 3.0))


def test_decode_applies_the_shift_when_the_vae_has_one():
    vae = _FakeVae(_ShiftedConfig())
    decoder = StreamingChunkDecoder(vae, vae_dtype=torch.float32, device="cpu")
    raw = _chunk(value=SCALING_FACTOR * 2.0)
    decoder.decode(raw)
    assert torch.allclose(vae.decoded[0], torch.full_like(raw, 2.0 + 0.25))


def test_chunks_are_counted_and_returned_on_the_cpu():
    vae = _FakeVae()
    decoder = StreamingChunkDecoder(vae, vae_dtype=torch.float32, device="cpu")
    out = decoder.decode(_chunk())
    assert decoder.chunks_decoded == 1
    assert out.device.type == "cpu"
    assert out.shape == (1, 32, 2, 4, 4)


def test_cache_is_dropped_when_a_decode_raises():
    class _Exploding(_FakeVae):
        def decode(self, latents, return_dict=True, streaming_mode=False):
            raise RuntimeError("decode failed")

    vae = _Exploding()
    with pytest.raises(RuntimeError):
        with StreamingChunkDecoder(vae, vae_dtype=torch.float32, device="cpu") as decoder:
            decoder.decode(_chunk())
    assert vae.clears == 2, "a failed stream must still leave the VAE cache clean"


def test_a_vae_without_a_scaling_factor_is_refused():
    class _NoScaleConfig:
        scaling_factor = 0.0
        shift_factor = None

    with pytest.raises(RuntimeError) as excinfo:
        StreamingChunkDecoder(_FakeVae(_NoScaleConfig()), vae_dtype=torch.float32, device="cpu")
    assert "scaling_factor" in str(excinfo.value)


def test_a_vae_without_a_stream_cache_is_refused():
    class _NoCache:
        config = _Config()

    with pytest.raises(TypeError) as excinfo:
        StreamingChunkDecoder(_NoCache(), vae_dtype=torch.float32, device="cpu")
    assert "streaming VAE" in str(excinfo.value)
