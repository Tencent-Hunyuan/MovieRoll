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

"""FP16 NDHWC kernels for single-stream 480p decode. Imported only on the CUDA fast path."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from movieroll.commons.kernels import kernel_device

from .streaming_vae import ConvTCache

FMT = torch.channels_last_3d
_FP8_ACT_SCALE = 4.0
_FP8_ACT_INV_SCALE = 0.25
_FP8_E4M3_MAX = 448.0
_UPSAMPLE_GAIN_MAX = 128.0
_HOST_WEIGHT_MIN_CHANNELS = 512


@triton.jit
def _norm(x, gamma, dst, rows, C: tl.constexpr, SWISH: tl.constexpr, P: tl.constexpr):
    row = tl.program_id(0) * P + tl.arange(0, P)
    ch = tl.arange(0, C)
    offset = row[:, None] * C + ch[None, :]
    val = tl.load(x + offset, mask=row[:, None] < rows, other=0.0).to(tl.float32)
    z = _normalize(val, gamma, ch, C)
    if SWISH:
        z *= tl.sigmoid(z)
    tl.store(dst + offset, z, mask=row[:, None] < rows)


@triton.jit
def _normalize(val, gamma, ch, C: tl.constexpr):
    length = tl.maximum(tl.sqrt(tl.sum(val * val, 1)), 1.0e-12)
    return val / length[:, None] * tl.sqrt(float(C)) * tl.load(gamma + ch)[None, :].to(tl.float32)


@lru_cache(None)
def probe(device):
    with torch.cuda.device(device):
        x = torch.ones(32, 128, device=device, dtype=torch.float16)
        _norm[(1,)](x, x[0], torch.empty_like(x), 32, 128, True, 32)
        torch.cuda.current_stream().synchronize()


def normalize(norm, x, swish=True):
    x = x.contiguous(memory_format=FMT)
    y = torch.empty_like(x, dtype=torch.float16)
    c = x.size(1)
    p = 4096 // c
    with kernel_device(x, norm.gamma):
        _norm[(triton.cdiv(x.numel() // c, p),)](x, norm.gamma, y, x.numel() // c, c, swish, p)
    return y


@triton.jit
def _pack(v, FP8: tl.constexpr, SCALE: tl.constexpr = _FP8_ACT_SCALE, LIMIT: tl.constexpr = _FP8_E4M3_MAX):
    """Scale activations before E4M3 conversion. The convolution removes both activation and weight gains."""
    if FP8:
        return tl.clamp(v.to(tl.float32) * SCALE, -LIMIT, LIMIT).to(tl.float8e4nv)
    else:
        return v


@triton.jit(do_not_specialize=["M"])
def _conv3d(x, weight, bias, scale, residual, out, M, H: tl.constexpr, W: tl.constexpr,
            I: tl.constexpr, O: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    # Reuse the same output-channel tiles across groups of eight spatial tiles.
    pid = tl.program_id(0)
    tiles_n = O // 128
    group = pid // (GROUP_M * tiles_n)
    size = tl.minimum(tl.cdiv(M, 128) - group * GROUP_M, GROUP_M)
    local = pid % (GROUP_M * tiles_n)
    m = (group * GROUP_M + local % size) * 128 + tl.arange(0, 128)
    n = (local // size) * 128 + tl.arange(0, 128)
    k = tl.arange(0, BK)

    # Map each flattened output pixel to its top-left corner in the NDHWC halo.
    pos = m if H * W % 128 == 0 else tl.minimum(m, M - 1)
    row = pos // W
    base = ((row // H * (H + 2) + row % H) * (W + 2) + pos % W) * I
    acc = tl.full((128, 128), 0, tl.float16)
    for step in range(27 * I // BK):
        tap = step // (I // BK)
        offset = ((tap // 9 * (H + 2) + tap // 3 % 3) * (W + 2) + tap % 3) * I + step % (I // BK) * BK
        a = tl.load(x + base[:, None] + offset + k[None, :])
        b = tl.load(weight + n[:, None] * 27 * I + step * BK + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float16)
    result = acc.to(tl.float32)
    if scale is not None:
        result *= tl.load(scale + n)[None, :]
    if bias is not None:
        result += tl.load(bias + n).to(tl.float32)[None, :]
    y = result.to(tl.float16)
    if residual is not None:
        y += tl.load(residual + pos[:, None] * O + n[None, :])
    dest = out + m[:, None] * O + n[None, :]
    if H * W % 128 == 0:
        tl.store(dest, y)
    else:
        tl.store(dest, y, mask=m[:, None] < M)


def _implicit(weight, bias, halo, scale, residual=None):
    _, i, t, h, w = halo.shape
    t, h, w = t - 2, h - 2, w - 2
    o = weight.size(0)
    out = torch.empty((1, o, t, h, w), device=halo.device, dtype=torch.float16, memory_format=FMT)
    wide = scale is not None and (i == 128 or o >= 4096)
    warps = 8 if scale is None and i == 1024 else 4
    grid = (triton.cdiv(t * h * w, 128) * (o // 128),)
    _conv3d[grid](halo, weight, bias, scale, residual, out, t * h * w, h, w, i, o,
                  128 if wide else 64, 8, num_warps=warps, num_stages=2 if wide else 3)
    return out


def _eligible(conv):
    return (isinstance(conv, torch.nn.Conv3d) and conv.kernel_size == (3, 3, 3)
            and conv.stride == conv.dilation == (1, 1, 1) and conv.groups == 1
            and conv.in_channels % 128 == conv.out_channels % 128 == 0)


@triton.jit(do_not_specialize=["T"])
def _pad(x, history, dst, fresh, T, H: tl.constexpr, W: tl.constexpr,
         C: tl.constexpr, OLD: tl.constexpr, FP8: tl.constexpr):
    off = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    pos = off // C
    u = pos % (W + 2)
    y = pos // (W + 2) % (H + 2)
    t = pos // ((H + 2) * (W + 2))
    pixel = tl.minimum(tl.maximum(y - 1, 0), H - 1) * W + tl.minimum(tl.maximum(u - 1, 0), W - 1)
    frame = tl.maximum(t - 2, -OLD)
    idx = (frame * H * W + pixel) * C + off % C
    val = tl.load(x + idx, mask=(t < T + 2) & (frame >= 0), other=0.0)
    packed = _pack(val, FP8)
    if OLD > 0:
        prev = tl.load(history + idx + OLD * H * W * C, mask=frame < 0, other=0.0)
        packed = tl.where(frame < 0, prev, packed)
    tl.store(dst + off, packed, mask=t < T + 2)
    # Copy only real interior pixels into the next history, including the T=1 case.
    start = tl.maximum(T, 2 - OLD)
    keep = (t >= start) & (t < T + 2) & (y > 0) & (y <= H) & (u > 0) & (u <= W)
    tl.store(fresh + ((t - start) * H * W + pixel) * C + off % C, packed, mask=keep)


def _history(x, cache, dtype, *, full=False):
    old = cache.frames
    if old is None and not full:
        return None
    if (old is None or old.ndim != 5 or old.shape[:2] != x.shape[:2] or old.shape[3:] != x.shape[3:]
            or old.size(2) not in ((2,) if full else (1, 2)) or old.dtype != dtype
            or old.device != x.device or not old.is_contiguous(memory_format=FMT)):
        raise ValueError("invalid channels-last convolution history")
    return old


@triton.jit(do_not_specialize=["T"])
def _padnorm(
    x,
    b,
    g,
    prev,
    halo,
    fresh,
    T,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    P: tl.constexpr,
    FP8: tl.constexpr,
):
    p = tl.program_id(0) * P + tl.arange(0, P)
    c = tl.arange(0, C)
    t = p // ((H + 2) * (W + 2))
    y = p // (W + 2) % (H + 2)
    u = p % (W + 2)
    j = tl.maximum(0, tl.minimum(H - 1, y - 1)) * W + tl.maximum(0, tl.minimum(W - 1, u - 1))
    off = ((t - 2) * H * W + j)[:, None] * C + c[None, :]
    a = tl.load(x + off, mask=((t >= 2) & (t < T + 2))[:, None], other=0.0).to(tl.float32)
    if b is not None:
        a = (a + tl.load(b + c)[None, :].to(tl.float32)).to(tl.float16).to(tl.float32)
    z = _normalize(a, g, c, C)
    z = _pack((z * tl.sigmoid(z)).to(tl.float16), FP8)
    old = tl.load(prev + (t * H * W + j)[:, None] * C + c[None, :], mask=(t < 2)[:, None], other=0.0)
    dst = halo + p[:, None] * C + c[None, :]
    if FP8:
        # Write the two disjoint regions directly to avoid FP8 select miscompilation on SM120.
        tl.store(dst, old, mask=(t < 2)[:, None])
        tl.store(dst, z, mask=((t >= 2) & (t < T + 2))[:, None])
    else:
        tl.store(dst, tl.where((t < 2)[:, None], old, z), mask=(t < T + 2)[:, None])
    inds = ((t - T) * H * W + j)[:, None] * C + c[None, :]
    tl.store(
        fresh + inds, z, mask=((t >= T) & (t < T + 2) & (y > 0) & (y <= H) & (u > 0) & (u <= W))[:, None]
    )


@triton.jit
def _plus(x, y, b, C: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    v = (tl.load(y + i).to(tl.float32) + tl.load(b + i % C).to(tl.float32)).to(tl.float16)
    tl.store(y + i, v + tl.load(x + i))


@triton.jit
def _up(x, h, out, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, R: tl.constexpr, S: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    t = i // (4 * H * W * C)
    y = i // (2 * W * C) % (2 * H)
    u = i // C % (2 * W)
    src = (t // R * H * W + y // 2 * W + u // 2) * R * 4 * C + ((t % R * 2 + y % 2) * 2 + u % 2) * C + i % C
    tl.store(out + i, tl.load(h + src) + tl.load(x + src // S))


def upsample(mod, x, z):
    """Fuse pixel shuffle, channel repeat and addition after the first-frame phase."""
    x = x.contiguous(memory_format=FMT)
    z = z.contiguous(memory_format=FMT)
    r = 2 if mod.add_temporal_upsample else 1
    _, d, t, h, w = z.shape
    c = d // (4 * r)
    out = torch.empty((1, c, t * r, h * 2, w * 2), device=x.device, dtype=x.dtype, memory_format=FMT)
    with kernel_device(x, z):
        _up[(out.numel() // 1024,)](x, z, out, h, w, c, r, mod.repeats)
    return out


def _stage_weight(conv, device):
    """Copy a pinned weight for this convolution only. Resident weights stay in place."""
    return conv.weight.to(device, non_blocking=True)


class DecoderKernels:
    """Per-decoder weights for implicit GEMM and cuDNN.

    Upsamplers consume unnormalized residuals. A quarter of the usual weight gain
    leaves FP16 accumulation headroom before the output is rescaled.
    """

    normalize = staticmethod(normalize)
    upsample = staticmethod(upsample)

    def __init__(self, decoder, mode, *, low_memory=False):
        self.low_memory = low_memory
        self.mode = mode
        self.device = decoder.conv_in.conv.weight.device
        self.scales = {}
        self.originals = {}
        if mode == "cudnn" and not low_memory:
            return
        try:
            self._prepare_weights(decoder)
        except Exception:
            # A failed pack must not leave a partially quantized decoder behind.
            self.restore()
            raise

    def _prepare_weights(self, decoder):
        mode = self.mode
        upsample_convs = {
            u.upsample.conv.conv for u in decoder.up if getattr(u, "upsample", None) is not None
        } if mode == "fp8" else ()
        for conv in filter(_eligible, decoder.modules()):
            scale = None
            if mode == "fp8":
                weight = conv.weight.detach()
                # Preserve parameter identity without keeping the full FP16 weights on the GPU.
                self.originals[conv] = conv.weight
                conv.weight.data = weight.cpu()
                peak = weight.abs().amax((1, 2, 3, 4)).float().clamp_min_(1e-6)
                target = 1.0 if conv in upsample_convs else _FP8_ACT_SCALE
                gain = (target / peak).clamp_max_(_UPSAMPLE_GAIN_MAX)
                packed = (weight.float() * gain[:, None, None, None, None]).to(torch.float8_e4m3fn)
                conv.weight = torch.nn.Parameter(packed, requires_grad=False)
                scale = (_FP8_ACT_SCALE * gain).reciprocal()
            if self.low_memory and conv.in_channels >= _HOST_WEIGHT_MIN_CHANNELS:
                # Stage the large early convolutions from pinned host memory.
                host = conv.weight.detach().cpu().pin_memory()
                if conv not in self.originals:
                    self.originals[conv] = conv.weight
                    conv.weight.data = host
                conv.weight = torch.nn.Parameter(host, requires_grad=False)
            if mode != "cudnn":
                self.scales[conv] = scale

    def restore(self, state=None):
        for conv, original in self.originals.items():
            original.data = original.data.to(self.device)
            conv.weight = original
        if state is not None and self.originals:
            if state.host_frames:
                state.move_conv_caches(self.device, state.host_frames)
                state.host_frames.clear()
            for cache in state.conv_caches.values():
                if cache.frames is not None and cache.frames.dtype == torch.float8_e4m3fn:
                    cache.frames = cache.frames.half() * _FP8_ACT_INV_SCALE
        self.originals.clear()
        self.scales.clear()

    def convolution(self, layer, x, cache):
        conv = layer.conv
        x = x.contiguous(memory_format=FMT)
        _, c, t, h, w = x.shape
        fp8 = conv.weight.dtype == torch.float8_e4m3fn
        old = _history(x, cache, conv.weight.dtype)
        length = old.size(2) if old is not None else 0
        halo = torch.empty((1, c, t + 2, h + 2, w + 2), dtype=conv.weight.dtype, device=x.device, memory_format=FMT)
        fresh = halo.new_empty((1, min(2, t + length), h, w, c)).permute(0, 4, 1, 2, 3)
        weight = _stage_weight(conv, x.device)
        with kernel_device(x, old, weight, self.scales.get(conv)):
            _pad[(triton.cdiv(halo.numel(), 1024),)](x, old, halo, fresh, t, h, w, c, length, fp8)
            if conv in self.scales:
                y = _implicit(weight, conv.bias, halo, self.scales[conv])
            else:
                y = torch.nn.functional.conv3d(halo, weight, conv.bias)
        return y, ConvTCache(fresh)

    def residual(self, mod, x, state, prefix):
        """Implicit GEMM fuses both biases and the skip. cuDNN defers biases to padnorm and plus."""
        x = x.contiguous(memory_format=FMT)
        z, bias = x, None
        for suffix, norm, layer in ((".conv1", mod.norm1, mod.conv1), (".conv2", mod.norm2, mod.conv2)):
            conv = layer.conv
            key = prefix + suffix
            prev = _history(z, state.conv_caches[key], conv.weight.dtype, full=True)
            _, c, t, h, w = z.shape
            z = z.contiguous(memory_format=FMT)
            halo = torch.empty((1, c, t + 2, h + 2, w + 2), dtype=prev.dtype, device=z.device, memory_format=FMT)
            fresh = torch.empty_like(prev, memory_format=FMT)
            p = 2048 // c
            weight = _stage_weight(conv, z.device)
            with kernel_device(z, bias, norm.gamma, prev, weight, conv.bias, self.scales.get(conv)):
                _padnorm[(triton.cdiv(halo.numel() // c, p),)](
                    z, bias, norm.gamma, prev, halo, fresh, t, h, w, c, p, prev.dtype == torch.float8_e4m3fn)
                state.conv_caches[key] = ConvTCache(fresh)
                if conv in self.scales:
                    skip = x if layer is mod.conv2 else None
                    z = _implicit(weight, conv.bias, halo, self.scales[conv], skip)
                    bias = None
                else:
                    z = torch.nn.functional.conv3d(halo, weight)
                    bias = conv.bias.half()
            del halo, weight
        if bias is not None:
            z = z.contiguous(memory_format=FMT)
            with kernel_device(x, z, bias):
                _plus[(z.numel() // 1024,)](x, z, bias, z.size(1))
        return z
