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

"""Incremental mp4 writing for streaming playback.

Frames are piped to ffmpeg as they are decoded and muxed into a fragmented mp4, so a player can open the file
while generation continues. `close()` remuxes the result to a plain mp4 (`-c copy`, no re-encode), which is what
a finished sample should be.
"""

import os
import subprocess

import numpy as np

_CHUNK_BYTES_WARN = 1 << 20


def _ffmpeg_exe():
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def as_numpy(value):
    """Return `value` as a numpy array, without importing torch for callers that pass one."""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def frames_from_chunk(chunk, already_unit_range=False):
    """Yield `[H, W, 3]` uint8 frames from one decoded chunk shaped `[C, T, H, W]`.

    The VAE returns pixels in [-1, 1]; pass `already_unit_range=True` for [0, 1] input.
    """
    video = as_numpy(chunk)
    if video.ndim == 5:
        video = video[0]
    if video.ndim != 4:
        raise ValueError(f"expected a [C, T, H, W] chunk, got shape {video.shape}")
    video = video.astype(np.float32, copy=False)
    if not already_unit_range:
        video = video / 2.0 + 0.5
    video = np.clip(video, 0.0, 1.0)
    frames = np.rint(video * 255.0).astype(np.uint8)
    for index in range(frames.shape[1]):
        yield np.ascontiguousarray(frames[:, index].transpose(1, 2, 0))


class FragmentedMp4Writer:
    """Pipe frames to ffmpeg as a fragmented mp4, then remux to a plain mp4 on close."""

    def __init__(self, path, size, fps=24, crf=18, preset="veryfast", keyframe_interval=8):
        # `-tune zerolatency` is what makes the file playable mid-write: x264 buffers `rc-lookahead` frames
        # (40 by default) before emitting anything, which would hold the first fragment back by ~2.5 chunks.
        width, height = int(size[0]), int(size[1])
        if width % 2 or height % 2:
            raise ValueError(f"h264 with yuv420p needs even frame sides, got {width}x{height}")
        self.path = str(path)
        self.width, self.height, self.fps = width, height, int(fps)
        self._fragmented_path = f"{self.path}.fragmented.mp4"
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._frames_written = 0
        self._closed = False
        self._proc = subprocess.Popen(
            [
                _ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(self.fps), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-preset", preset, "-tune", "zerolatency", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-g", str(int(keyframe_interval)),
                "-flush_packets", "1",
                "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                self._fragmented_path,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame):
        """Append one `[H, W, 3]` uint8 frame."""
        frame = np.ascontiguousarray(frame)
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"expected a {self.height}x{self.width}x3 uint8 frame, got {frame.shape} {frame.dtype}"
            )
        try:
            self._proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            raise RuntimeError(f"ffmpeg stopped accepting frames: {self._stderr_tail()}") from None
        self._frames_written += 1

    def write_chunk(self, chunk, already_unit_range=False):
        """Append every frame of one decoded chunk; returns how many were written."""
        written = 0
        for frame in frames_from_chunk(chunk, already_unit_range=already_unit_range):
            self.write(frame)
            written += 1
        return written

    def _stderr_tail(self, limit=2000):
        try:
            data = self._proc.stderr.read() if self._proc.stderr else b""
        except Exception:
            data = b""
        return data.decode("utf-8", "replace")[-limit:]

    def close(self):
        """Finish the fragmented file, remux it losslessly, and leave `path` in place."""
        if self._closed:
            return self.path
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            code = self._proc.wait()
        finally:
            if self._proc.stderr is not None:
                self._proc.stderr.close()
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with {code}: {self._stderr_tail()}")
        remux = subprocess.run(
            [
                _ffmpeg_exe(), "-y", "-loglevel", "error",
                "-i", self._fragmented_path,
                "-c", "copy", "-movflags", "+faststart", self.path,
            ],
            capture_output=True,
        )
        if remux.returncode != 0:
            raise RuntimeError(
                f"remux to a plain mp4 failed: {remux.stderr.decode('utf-8', 'replace')[-2000:]}"
            )
        os.remove(self._fragmented_path)
        return self.path

    @property
    def frames_written(self):
        return self._frames_written

    def abort(self):
        """Stop without remuxing and drop the partial file."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait()
        finally:
            if self._proc.stderr is not None:
                self._proc.stderr.close()
            if os.path.exists(self._fragmented_path):
                os.remove(self._fragmented_path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False
