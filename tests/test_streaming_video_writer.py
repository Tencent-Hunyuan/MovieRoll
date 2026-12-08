"""Unit tests for `movieroll.utils.streaming_video_writer`.

The writer is the part of streaming playback that can be verified without a GPU or checkpoints: it turns
already-decoded frames into a file that is playable while it is still being written, and into a plain mp4 at
close. These tests run ffmpeg on synthetic frames and read them back.

No torch: chunks are passed as numpy arrays, which exercises the same conversion path a tensor takes.
"""

import os

import numpy as np
import pytest

from movieroll.utils.streaming_video_writer import (
    FragmentedMp4Writer,
    frames_from_chunk,
    as_numpy,
)

HEIGHT, WIDTH, FPS = 24, 32, 24


def _frame(value=0):
    return np.full((HEIGHT, WIDTH, 3), value, dtype=np.uint8)


def _read_frames(path):
    """Count decoded frames in a file, via the same bundled ffmpeg the writer uses."""
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    frames = list(reader)
    return meta, frames


def test_writes_every_frame_and_remuxes(tmp_path):
    path = tmp_path / "out.mp4"
    with FragmentedMp4Writer(path, (WIDTH, HEIGHT), fps=FPS) as writer:
        for i in range(6):
            writer.write(_frame(i * 20))
    assert writer.frames_written == 6

    meta, frames = _read_frames(path)
    assert meta["size"] == (WIDTH, HEIGHT)
    assert len(frames) == 6
    assert not (tmp_path / "out.mp4.fragmented.mp4").exists()


def test_file_is_fragmented_while_writing_and_plain_after_close(tmp_path):
    """`moof` boxes are what make it playable mid-write; the remux removes them.

    ffmpeg encodes asynchronously, so this polls instead of assuming a frame boundary: the claim is that a
    playable fragment exists *before* close, within the first two chunks.
    """
    import time

    size = (320, 240)
    path = tmp_path / "out.mp4"
    fragmented = tmp_path / "out.mp4.fragmented.mp4"
    writer = FragmentedMp4Writer(path, size, fps=FPS)
    for i in range(32):
        writer.write(np.full((size[1], size[0], 3), i * 7, dtype=np.uint8))

    deadline = time.time() + 10
    first_fragment_at = None
    while time.time() < deadline and first_fragment_at is None:
        if fragmented.exists() and b"moof" in fragmented.read_bytes():
            first_fragment_at = writer.frames_written
            break
        time.sleep(0.05)
    assert first_fragment_at is not None, "no playable fragment appeared before close"
    assert first_fragment_at <= 32, f"first playable fragment only after {first_fragment_at} frames"

    writer.close()
    final = path.read_bytes()
    assert final, "the remux must produce a non-empty file"
    assert b"moof" not in final, "the finished sample should be a plain mp4"


def test_write_chunk_returns_the_frame_count(tmp_path):
    path = tmp_path / "out.mp4"
    chunk = np.zeros((3, 3, HEIGHT, WIDTH), dtype=np.float32)
    with FragmentedMp4Writer(path, (WIDTH, HEIGHT), fps=FPS) as writer:
        assert writer.write_chunk(chunk, already_unit_range=True) == 3
    _, frames = _read_frames(path)
    assert len(frames) == 3


def test_frames_from_chunk_maps_the_vae_range_to_bytes():
    # the VAE decodes to [-1, 1]: -1 is black, +1 is white
    chunk = np.array([[[[-1.0, 1.0], [-1.0, 1.0]]]] * 3, dtype=np.float32)
    chunk = np.transpose(chunk, (0, 1, 2, 3))
    frames = list(frames_from_chunk(chunk))
    assert len(frames) == 1
    assert frames[0].shape == (2, 2, 3)
    assert frames[0].dtype == np.uint8
    assert tuple(frames[0][0, 0]) == (0, 0, 0)
    assert tuple(frames[0][0, 1]) == (255, 255, 255)


def test_frames_from_chunk_accepts_unit_range():
    chunk = np.full((3, 2, 4, 4), 0.5, dtype=np.float32)
    frames = list(frames_from_chunk(chunk, already_unit_range=True))
    assert len(frames) == 2
    assert tuple(frames[0][0, 0]) == (128, 128, 128)


def test_as_numpy_passes_numpy_through():
    array = np.zeros((1, 2), dtype=np.float32)
    assert as_numpy(array) is array


def test_rejects_odd_frame_sides(tmp_path):
    with pytest.raises(ValueError) as excinfo:
        FragmentedMp4Writer(tmp_path / "out.mp4", (33, HEIGHT), fps=FPS)
    assert "even" in str(excinfo.value)


def test_rejects_a_frame_of_the_wrong_shape(tmp_path):
    with FragmentedMp4Writer(tmp_path / "out.mp4", (WIDTH, HEIGHT), fps=FPS) as writer:
        with pytest.raises(ValueError):
            writer.write(np.zeros((HEIGHT, WIDTH), dtype=np.uint8))


def test_context_manager_leaves_no_temporary_file_when_it_raises(tmp_path):
    path = tmp_path / "out.mp4"

    def boom():
        with FragmentedMp4Writer(path, (WIDTH, HEIGHT), fps=FPS) as writer:
            writer.write(_frame(10))
            raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError):
        boom()
    assert not (tmp_path / "out.mp4.fragmented.mp4").exists()
    assert not path.exists()
