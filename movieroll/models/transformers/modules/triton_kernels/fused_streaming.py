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

"""Single-sample BF16 inference kernels for the distilled 16-head, width-2048 model."""

import torch
import triton
import triton.language as tl

from movieroll.commons.constants import DISTILLED_54_SPEC
from movieroll.commons.kernels import kernel_device

from .fused_int8 import quantize_rowwise
from .fused_layernorm import compile_layer_norm

# The specialized kernels below assume these compile-time dimensions.
_WIDTH, _HEADS = DISTILLED_54_SPEC[:2]
_HEAD_DIM = _WIDTH // _HEADS
_QKV_WIDTH = 3 * _WIDTH


@triton.jit
def _as_bf(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _qkpack(qkv, weights, cos, sin, out, store, offset, eps, stride_s, stride_h, MODE: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    seq = pid // 16
    head = pid % 16
    col = tl.arange(0, 128)
    # Modes 0 and 1 read interleaved QKV. Mode 2 rotates already normalized historical keys.
    if MODE == 2:
        addr = pid * 128
        value = tl.load(qkv + addr + col).to(tl.float32)
    else:
        addr = seq * 6144 + MODE * 2048 + head * 128
        raw = tl.load(qkv + addr + col).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(raw * raw, axis=0) * (1.0 / 128.0) + eps)
        value = _as_bf(raw * rstd * tl.load(weights + col).to(tl.float32))
        if CACHE:
            tl.store(store + pid * 128 + col, value.to(tl.bfloat16))
    freq = (seq + offset) * 128
    even, odd = tl.split(tl.reshape(value, (64, 2)))
    rotated = tl.reshape(tl.join(-odd, even), (128,))
    final = value * tl.load(cos + freq + col).to(tl.float32) + rotated * tl.load(sin + freq + col).to(tl.float32)
    tl.store(out + (seq + offset) * stride_s + head * stride_h + col, final.to(tl.bfloat16))


def qkpack(qkv, query_norm, key_norm, freq_q, freq_k, cache, save, extra, *, merge_extra=True, hnd=False):
    if qkv.ndim != 3 or qkv.size(0) != 1 or qkv.size(-1) != _QKV_WIDTH or not qkv.is_contiguous():
        raise ValueError("expected contiguous QKV of shape (1, length, 6144)")
    length = qkv.size(1)
    if cache is not None and (len(cache) != 2 or cache[0].ndim != 4):
        raise ValueError("expected a pair of four-dimensional KV tensors")
    past = 0 if cache is None else cache[0].size(1)
    if not length or extra < 0:
        raise ValueError("invalid packed sequence length")
    for pair, rows in ((freq_q, length), (freq_k, past + length)):
        if pair is None or len(pair) != 2 or any(t.shape != (rows, _HEAD_DIM) for t in pair):
            raise ValueError(f"expected cosine and sine RoPE frequencies of shape ({rows}, 128)")
    if cache is not None and (not cache[0].is_contiguous()
                              or any(t.shape != (1, past, _HEADS, _HEAD_DIM) for t in cache)):
        raise ValueError("expected contiguous historical keys and matching values")

    # The API is always NHD. A transposed view lets Sparge write HND without a second buffer.
    def buffer(n):
        if hnd:
            return qkv.new_empty(1, _HEADS, n, _HEAD_DIM).transpose(1, 2)
        return qkv.new_empty(1, n, _HEADS, _HEAD_DIM)

    key = buffer(length + past + extra)
    value = buffer(length + past + extra)
    query = buffer(length + (extra if merge_extra and not past else 0))
    saved = key.new_empty(1, length, _HEADS, _HEAD_DIM) if save else None
    cosq, sinq = [freq.contiguous() for freq in freq_q]
    cosk, sink = [freq.contiguous() for freq in freq_k]
    # Without prefetch, stage CPU history only for this pack. Saved keys remain pre-RoPE.
    if cache is not None and not cache[0].is_cuda:
        cache = tuple(x.to(qkv.device, non_blocking=True) for x in cache)
    with kernel_device(qkv, query_norm.weight, key_norm.weight, cosq, sinq, cosk, sink, *(cache or ())):
        _qkpack[(length * _HEADS,)](
            qkv, query_norm.weight, cosq, sinq, query, None, 0, query_norm.eps,
            query.stride(1), query.stride(2), 0, False, num_warps=1,
        )
        _qkpack[(length * _HEADS,)](
            qkv, key_norm.weight, cosk, sink, key, saved, past, key_norm.eps,
            key.stride(1), key.stride(2), 1, save, num_warps=1,
        )
        if past:
            _qkpack[(past * _HEADS,)](
                cache[0], None, cosk, sink, key, None, 0, key_norm.eps,
                key.stride(1), key.stride(2), 2, False, num_warps=1,
            )
            value[:, :past].copy_(cache[1])
    fresh = value[:, past : past + length]
    fresh.copy_(qkv[:, :, 2 * _WIDTH:].view(1, length, _HEADS, _HEAD_DIM))
    return query, key, value, ((saved, fresh) if save else None)


@triton.jit
def _gate(x, gate, skip, out, GSTRIDE: tl.constexpr, TOKENS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + offset).to(tl.float32)
    gain = tl.load(gate + (offset // (2048 * TOKENS)) * GSTRIDE + offset % 2048).to(tl.float32)
    residual = tl.load(skip + offset).to(tl.float32)
    # Preserve the BF16 rounding between the gate and residual even with contraction enabled.
    product = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[value, gain], dtype=tl.float32, is_pure=True, pack=1
    )
    rounded = tl.inline_asm_elementwise(
        "{ .reg .b16 tmp; cvt.rn.bf16.f32 tmp, $1; cvt.f32.bf16 $0, tmp; }",
        constraints="=f,f",
        args=[product],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out + offset, rounded + residual)


def add(x, gate, skip):
    result = torch.empty_like(skip, memory_format=torch.contiguous_format)
    with kernel_device(x, gate, skip):
        _gate[(x.numel() // 1024,)](
            x.contiguous(), gate, skip.contiguous(), result, gate.stride(1), x.size(1) // gate.size(1), 1024
        )
    return result


@triton.jit
def _affine(
    x,
    shift,
    scale,
    out,
    STRIDE: tl.constexpr,
    TOKENS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    offset = row * 2048 + col
    index = row // TOKENS * STRIDE + col
    norm = tl.load(x + offset).to(tl.float32)
    gain = _as_bf(1.0 + tl.load(scale + index).to(tl.float32))
    bias = tl.load(shift + index).to(tl.float32)
    tl.store(out + offset, (norm * gain + bias).to(tl.bfloat16))


def _affine_layout(x, shift, scale):
    return (x.is_cuda and x.ndim == 3 and x.size(0) == 1 and x.size(1) > 0 and x.size(2) == _WIDTH
            and shift.shape == scale.shape and scale.ndim == 3 and scale.size(0) == 1 and scale.size(2) == _WIDTH
            and scale.size(1) > 0 and x.size(1) % scale.size(1) == 0
            and shift.dtype == scale.dtype == torch.bfloat16 and shift.stride(-1) == scale.stride(-1) == 1
            and shift.stride(1) == scale.stride(1))


def _affine_kernel(norm, x, shift, scale):
    if (_affine_layout(x, shift, scale) and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.data_ptr() % 8 == 0 and norm.eps == 1e-6 and norm.weight is None and norm.bias is None):
        return compile_layer_norm(x.device)


def affine_quantize(norm, x, shift, scale):
    kernel = _affine_kernel(norm, x, shift, scale)
    if kernel is None:
        return quantize_rowwise(affine(norm, x, shift, scale).flatten(0, 1))
    q = torch.empty((x.size(1), _WIDTH), dtype=torch.int8, device=x.device)
    scales = torch.empty(x.size(1), dtype=torch.float32, device=x.device)
    kernel(x, shift, scale, q, x.size(1) // scale.size(1), scales)
    return q, scales


def affine(norm, x, shift, scale):
    if x.size(1) == 0:
        return torch.empty_like(x, dtype=torch.bfloat16)
    kernel = _affine_kernel(norm, x, shift, scale)
    if kernel is None and not _affine_layout(x, shift, scale):
        grouped = norm(x).unflatten(1, (scale.size(1), -1))
        gain = (1 + scale).unsqueeze(2).float()
        return (grouped.float() * gain + shift.unsqueeze(2).float()).flatten(1, 2).bfloat16()
    tokens = x.size(1) // scale.size(1)
    result = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    if kernel is not None:
        kernel(x, shift, scale, result, tokens)
    else:
        with kernel_device(x, shift, scale):
            _affine[(x.size(1),)](
                norm(x).contiguous(),
                shift,
                scale,
                result,
                scale.stride(1),
                tokens,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return result
