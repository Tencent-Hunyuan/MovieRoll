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

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import threading

import numpy as np


def _ffmpeg_exe():
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def _remove_if_exists(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def as_numpy(value):
    """Return `value` as a numpy array, without importing torch for callers that pass one."""
    if hasattr(value, "detach"):
        tensor = value.detach()
        if getattr(tensor, "is_floating_point", lambda: False)():
            tensor = tensor.float()
        return tensor.cpu().numpy()
    return np.asarray(value)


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


class FragmentedMP4Writer:
    """Pipe frames to ffmpeg as a fragmented mp4, then remux to a plain mp4 on close."""

    _TIMEOUT = 60

    def __init__(self, path, size, fps=24, crf=18, preset="veryfast", keyframe_interval=8, *, async_write=False):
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
        self._state = "open"
        # Serialize producers, but let abort terminate ffmpeg while a write or future is blocked.
        self._io_lock = threading.Lock()
        self._lock = threading.RLock()
        self._pending = None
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
        self._pool = ThreadPoolExecutor(max_workers=1) if async_write else None
        # Drain stderr continuously so ffmpeg cannot stall on a full pipe buffer during long runs.
        self._stderr_chunks = deque()
        self._stderr_bytes = 0
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self, limit=8192):
        try:
            for chunk in iter(lambda: self._proc.stderr.read(4096), b""):
                self._stderr_chunks.append(chunk)
                self._stderr_bytes += len(chunk)
                while self._stderr_bytes > limit:
                    self._stderr_bytes -= len(self._stderr_chunks.popleft())
        finally:
            self._proc.stderr.close()

    def _stderr_tail(self, limit=2000):
        self._stderr_thread.join(timeout=2.0)
        return b"".join(self._stderr_chunks).decode("utf-8", "replace")[-limit:]

    def _close_stdin(self, *, ignore_errors=False):
        if self._proc.stdin is not None and not self._proc.stdin.closed:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
            except (OSError, ValueError, RuntimeError):
                if not ignore_errors:
                    raise

    def _stop_proc(self, terminate=False):
        if terminate:
            if self._proc.poll() is None:
                self._proc.terminate()
            try:
                code = self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                code = self._proc.wait(timeout=5.0)
            self._close_stdin(ignore_errors=True)
        else:
            self._close_stdin()
            code = self._proc.wait(timeout=self._TIMEOUT)
        self._stderr_thread.join(timeout=2.0)
        return code

    def write(self, frame):
        """Append one `[H, W, 3]` uint8 frame."""
        with self._io_lock:
            self._drain()
            with self._lock:
                self._require_open()
                if self._pool is not None:
                    self._pending = self._pool.submit(self._write_frame, frame)
            if self._pool is None:
                self._write_frame(frame)
            else:
                self._drain()

    def _require_open(self):
        if self._state != "open":
            raise RuntimeError(f"MP4 writer is {self._state}")

    def _write_frame(self, frame):
        frame = np.ascontiguousarray(frame)
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"expected a {self.height}x{self.width}x3 uint8 frame, got {frame.shape} {frame.dtype}"
            )
        try:
            self._proc.stdin.write(frame.tobytes())
            if self._pool is not None:
                # Keep even a final short buffered write inside the timed worker.
                self._proc.stdin.flush()
        except BrokenPipeError:
            raise RuntimeError(f"ffmpeg stopped accepting frames: {self._stderr_tail()}") from None
        self._frames_written += 1

    def write_chunk(self, chunk, already_unit_range=False):
        """Return the frame count. Async callers transfer ownership of the CPU chunk."""
        with self._io_lock:
            self._drain()
            with self._lock:
                self._require_open()
                if self._pool is not None:
                    self._pending = self._pool.submit(self._write_chunk, chunk, already_unit_range)
                    return chunk.shape[-3]
            return self._write_chunk(chunk, already_unit_range)

    def _drain(self):
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is not None:
            try:
                pending.result(timeout=self._TIMEOUT)
            except BaseException:
                self.abort()
                raise

    def _write_chunk(self, chunk, already_unit_range):
        written = 0
        for frame in frames_from_chunk(chunk, already_unit_range=already_unit_range):
            self._write_frame(frame)
            written += 1
        return written

    def close(self):
        """Finish the fragmented file, remux it losslessly, and leave `path` in place."""
        with self._io_lock:
            self._drain()
            with self._lock:
                if self._state == "closed":
                    return self.path if self._frames_written else None
                self._require_open()
                self._state = "closing"
                try:
                    if self._pool is not None:
                        self._pool.shutdown()
                    if self._frames_written:
                        self._publish()
                    else:
                        self._stop_proc(terminate=True)
                        _remove_if_exists(self._fragmented_path)
                except BaseException:
                    self.abort()
                    raise
                self._state = "closed"
                return self.path if self._frames_written else None

    def _publish(self):
        code = self._stop_proc()
        if code != 0:
            _remove_if_exists(self._fragmented_path)
            raise RuntimeError(f"ffmpeg exited with {code}: {self._stderr_tail()}")
        remux_path = f"{self.path}.remux.mp4"
        try:
            remux = subprocess.run(
                [
                    _ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-i", self._fragmented_path,
                    "-c", "copy", "-movflags", "+faststart", remux_path,
                ],
                capture_output=True, timeout=self._TIMEOUT,
            )
            if remux.returncode != 0:
                raise RuntimeError(
                    f"remux to a plain mp4 failed: {remux.stderr.decode('utf-8', 'replace')[-2000:]}"
                )
            os.replace(remux_path, self.path)
        finally:
            _remove_if_exists(remux_path)
        _remove_if_exists(self._fragmented_path)

    @property
    def fragmented_path(self):
        return self._fragmented_path

    @property
    def frames_written(self):
        return self._frames_written

    def abort(self):
        """Stop without remuxing and drop the partial file."""
        with self._lock:
            if self._state in ("closed", "aborted"):
                return
            self._state = "aborted"
            try:
                # Kill the reader before joining a worker blocked in stdin.write().
                self._stop_proc(terminate=True)
            finally:
                if self._pool is not None:
                    self._pool.shutdown(wait=False, cancel_futures=True)
                self._pending = None
                _remove_if_exists(self._fragmented_path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


FragmentedMp4Writer = FragmentedMP4Writer
