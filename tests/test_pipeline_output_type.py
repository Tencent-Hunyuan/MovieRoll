"""Contract tests for `MovieRollStreamingPipeline.__call__`'s output handling.

`output_type="latent"` feeds the Stage-2 ODE validation decode, which undoes scaling_factor / shift_factor
itself, so the latents have to come back raw: the pixel normalisation (x / 2 + 0.5).clamp(0, 1) squeezes a
std-1 latent into a narrow band and clips it. The decoded branch must still return [0, 1] pixels.

CPU only, no checkpoints: the denoising loop is replaced by a stub that drops fixed chunks in the output list.
Run with `pytest tests/test_pipeline_output_type.py`.
"""

import types

import pytest
import torch

from movieroll.pipelines.movieroll_pipeline import MovieRollStreamingPipeline

SCALING_FACTOR = 12.0
SHIFT_FACTOR = 0.25
PATCH_SIZE = (1, 2, 2)
CHUNK_SIZE = 2
VIDEO_LENGTH = 17  # -> 5 latent frames -> chunks of 3 + 2 (first chunk carries the 1-frame prefix)
LATENT_FRAMES = 5
CHUNK_SIZES = [3, 2]


class _VaeConfig:
    scaling_factor = SCALING_FACTOR
    shift_factor = SHIFT_FACTOR


class _FakeVae:
    """Records every latent tensor handed to `decode` and returns pixels that overshoot [-1, 1]."""

    def __init__(self, decoded):
        self.config = _VaeConfig()
        self.decoded = decoded
        self.use_spatial_tiling = False
        self.use_temporal_tiling = False
        self.tile_sample_min_size = None
        self.tile_latent_min_size = None

    def enable_tiling(self):
        self.use_spatial_tiling = True

    def disable_tiling(self):
        self.use_spatial_tiling = False

    def decode(self, latents, return_dict=True):
        assert return_dict is False
        self.decoded.append(latents.clone())
        # [-1.5, 1.5] pixels, so the clamp to [-1, 1] is visible at both ends
        pixels = torch.linspace(-1.5, 1.5, 3 * latents[0, 0].numel()).reshape(1, 3, *latents.shape[2:])
        return (pixels,)


def _raw_latents():
    """One std-1 latent for the whole video, sliced into the chunks the stub returns."""
    g = torch.Generator().manual_seed(59)
    return torch.randn(1, 16, LATENT_FRAMES, 2, 2, generator=g)


def _expected_latents():
    return _raw_latents()


def _pipeline(monkeypatch, decoded):
    pipe = MovieRollStreamingPipeline.__new__(MovieRollStreamingPipeline)
    # DiffusionPipeline.__setattr__ consults `self.config` when an attribute is re-assigned, which `__call__`
    # does for `rolling_queue`.
    pipe._internal_dict = {}
    pipe.target_dtype = torch.float32
    pipe.vae_dtype = torch.float32
    pipe.enable_offloading = False
    pipe.vae = _FakeVae(decoded)
    pipe.transformer = types.SimpleNamespace(
        config=types.SimpleNamespace(in_channels=16), patch_size=PATCH_SIZE,
        kv_cache_manager=types.SimpleNamespace(clear_kv_cache=lambda: None),
    )
    pipe.rolling_queue = types.SimpleNamespace(clear=lambda: None)
    pipe.scheduler = object()
    pipe.streaming_config = types.SimpleNamespace(
        chunk_size=CHUNK_SIZE, window_size=1, context_noise_enabled=False, cfg_min=1.0, cfg_max=4.0,
    )
    pipe.vae_scale_factor = 16
    monkeypatch.setattr(MovieRollStreamingPipeline, "_exec_device", property(lambda self: "cpu"))
    pipe.check_inputs = lambda prompt, height, width: None
    pipe._check_streaming_scheduler = lambda: None
    pipe.prepare_timesteps = lambda n, device, timesteps: (torch.arange(n), n)
    pipe._encode_event_prompts = lambda prompts, device, negative_prompt: [None]

    def _generate(**kw):
        assert kw["chunk_sizes"] == CHUNK_SIZES
        raw = _raw_latents()
        offset = 0
        for size in kw["chunk_sizes"]:
            kw["pop_kwargs"]["output_latents"].append(raw[:, :, offset:offset + size])
            offset += size
        return 0

    pipe._generate_strategy_prompt_switch = _generate
    return pipe


def test_latent_output_is_raw(monkeypatch):
    decoded = []
    pipe = _pipeline(monkeypatch, decoded)
    out = pipe(prompt="a cat", height=32, width=32, video_length=VIDEO_LENGTH, output_type="latent")
    latents = out.videos
    assert latents.shape == (1, 16, LATENT_FRAMES, 2, 2)
    assert not decoded, "output_type='latent' must not run the VAE"
    torch.testing.assert_close(latents, _expected_latents())
    assert latents.min() < 0 and latents.max() > 1, "raw latents are not confined to [0, 1]"
    assert latents.std() > 0.5, "a std-1 latent must not be squeezed into a narrow band"


def test_decoded_output_is_normalised_pixels(monkeypatch):
    decoded = []
    pipe = _pipeline(monkeypatch, decoded)
    out = pipe(prompt="a cat", height=32, width=32, video_length=VIDEO_LENGTH)
    video = out.videos
    assert video.shape == (1, 3, LATENT_FRAMES, 2, 2)
    assert video.dtype == torch.float32
    assert video.min() == 0 and video.max() == 1, "the decoded pixels are clamped to [0, 1]"
    # the VAE got the unscaled latent, not the raw one
    handed = torch.cat(decoded, dim=2)
    torch.testing.assert_close(handed, _expected_latents() / SCALING_FACTOR + SHIFT_FACTOR)


@pytest.mark.parametrize("output_type", ["pt", "video"])
def test_non_latent_output_types_decode(monkeypatch, output_type):
    pipe = _pipeline(monkeypatch, [])
    out = pipe(prompt="a cat", height=32, width=32, video_length=VIDEO_LENGTH, output_type=output_type)
    assert out.videos.shape == (1, 3, LATENT_FRAMES, 2, 2)


def test_latent_output_ignores_vae_scaling(monkeypatch):
    # The shift/scaling must not be applied anywhere on the latent branch, so a change of the VAE
    # factors leaves the returned tensor identical.
    latents = []
    for factor, shift in ((12.0, 0.25), (0.18215, None)):
        pipe = _pipeline(monkeypatch, [])
        pipe.vae.config = types.SimpleNamespace(scaling_factor=factor, shift_factor=shift)
        latents.append(pipe(prompt="a cat", height=32, width=32, video_length=VIDEO_LENGTH, output_type="latent").videos)
    torch.testing.assert_close(latents[0], latents[1])
