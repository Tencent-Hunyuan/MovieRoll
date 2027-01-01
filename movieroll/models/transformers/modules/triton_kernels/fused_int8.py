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

"""Inference-only rowwise W8A8 projections for the double-stream blocks."""

import warnings

import torch
from torch import nn
from torch.nn import functional as F

from movieroll.commons.constants import INT8_QUANTIZATION as QUANTIZATION
from movieroll.commons.kernels import kernel_device, optional_kernel_errors, supports_inference_kernels

from ..modulate_layers import apply_gate
from . import TRITON_AVAILABLE

PROJECTIONS = tuple(
    f"{stream}_{name}" for stream in ("img", "txt") for name in ("attn_qkv", "attn_proj", "mlp.fc1", "mlp.fc2")
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra.cuda import libdevice
    except (ImportError, OSError):
        try:
            from triton.language import libdevice
        except (ImportError, OSError):
            libdevice = None

    @triton.jit
    def _quantize(X, Q, S, K: tl.constexpr, BLOCK: tl.constexpr, GELU: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        idx = row * K + col
        x = tl.load(X + idx, col < K, 0.).to(tl.float32)
        if GELU:
            # Preserve the BF16 boundary between tanh-GELU and the row reduction.
            z = 0.7978845608028654 * (x + 0.044715 * (x * x * x))
            x = (0.5 * x * (1. + libdevice.tanh(z))).to(tl.bfloat16).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), 0) / 127., 1e-12)
        q = libdevice.rint(tl.div_rn(x, scale))
        tl.store(Q + idx, tl.clamp(q, -127., 127.).to(tl.int8), col < K)
        tl.store(S + row, scale)

    @triton.jit
    def _dequantize(C, A, W, B, Y, N: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        row = (pid // tl.cdiv(N, BLOCK)).to(tl.int64)
        col = pid % tl.cdiv(N, BLOCK) * BLOCK + tl.arange(0, BLOCK)
        idx = row * N + col
        acc = tl.load(C + idx, col < N, 0).to(tl.float32)
        y = acc * tl.load(A + row) * tl.load(W + col, col < N, 0.)
        if B is not None:
            y += tl.load(B + col, col < N, 0.).to(tl.float32)
        tl.store(Y + idx, y, col < N)

    @triton.jit
    def _int8_gemm(A, W, SA, SW, B, Y, M, N, K, G, R, GSTRIDE, TOKENS,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
        # N and K are tile-aligned. Remap only the last partial M tile's reads.
        pid = tl.program_id(0)
        tiles_n = N // BN
        group = GROUP_M * tiles_n
        first = pid // group * GROUP_M
        rows = tl.minimum(tl.cdiv(M, BM) - first, GROUP_M)
        rm = ((first + pid % group % rows) * BM + tl.arange(0, BM)).to(tl.int64)
        rn = ((pid % group // rows) * BN + tl.arange(0, BN)).to(tl.int64)
        rk = tl.arange(0, BK)
        a = A + tl.where(rm < M, rm, 0)[:, None] * K + rk[None, :]
        w = W + rn[:, None] * K + rk[None, :]
        acc = tl.full((BM, BN), 0, tl.int32)
        for _ in range(K // BK):
            acc = tl.dot(tl.load(a), tl.trans(tl.load(w)), acc, out_dtype=tl.int32)
            a += BK
            w += BK
        y = acc.to(tl.float32) * tl.load(SA + rm, rm < M, 0.)[:, None] * tl.load(SW + rn)[None, :]
        if B is not None:
            y += tl.load(B + rn).to(tl.float32)[None, :]
        idx = rm[:, None] * N + rn[None, :]
        if G is not None:
            # Match the two BF16 boundaries in projection -> apply_gate -> residual.
            g = tl.load(G + (rm // TOKENS)[:, None] * GSTRIDE + rn[None, :], rm[:, None] < M, 0.)
            skip = tl.load(R + idx, rm[:, None] < M, 0.)
            product = y.to(tl.bfloat16).to(tl.float32) * g.to(tl.float32)
            y = product.to(tl.bfloat16).to(tl.float32) + skip.to(tl.float32)
        tl.store(Y + idx, y, rm[:, None] < M)


_FAILED_GEMM = set()

# (BM, BN, BK, warps, stages, GROUP_M) for the rolling window and clean KV.
_WINDOW = {
    (2048, 6144): (128, 256, 64, 8, 3, 32),
    (2048, 2048): (256, 128, 64, 8, 2, 16),
    (2048, 8192): (128, 256, 64, 8, 2, 4),
    (8192, 2048): (256, 128, 64, 8, 3, 8),
}
_CLEAN = {
    (2048, 6144): (128, 128, 64, 4, 4, 32),
    (2048, 2048): (128, 128, 128, 4, 3, 32),
    (2048, 8192): (128, 256, 64, 8, 4, 32),
    (8192, 2048): (128, 128, 64, 4, 3, 32),
}


def _tile(m, k, n):
    if m < 512:
        return (32 if m <= 64 else 64, 64, 64, 4, 3, 4)
    table = _WINDOW if m >= 16384 else _CLEAN
    return table.get((k, n), (128, 64, 64, 4, 3, 8))


def quantize_rowwise(x, *, gelu=False):
    m, k = x.shape
    if not k:
        return x.to(torch.int8), torch.full((m,), 1e-12, device=x.device, dtype=torch.float32)
    if (TRITON_AVAILABLE and libdevice is not None and m and k <= 65536
            and (not gelu or x.dtype == torch.bfloat16) and supports_inference_kernels(x.device)):
        q = torch.empty((m, k), dtype=torch.int8, device=x.device)
        scale = torch.empty(m, dtype=torch.float32, device=x.device)
        try:
            with kernel_device(x):
                _quantize[(m,)](x.contiguous(), q, scale, k, triton.next_power_of_2(k), gelu,
                                num_warps=8 if gelu and m < 16384 and k >= 8192 else 4)
            return q, scale
        except torch.OutOfMemoryError:
            raise
        except optional_kernel_errors() as error:
            warnings.warn(f"Triton row quantization unavailable, falling back to PyTorch: {error}")
    if gelu:
        x = F.gelu(x, approximate="tanh")
    x = x.float()
    scale = (x.abs().amax(1) / 127).clamp_min_(1e-12)
    return (x / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8).contiguous(), scale


def gelu_quantize(x):
    return quantize_rowwise(x.reshape(-1, x.size(-1)), gelu=True)


def dequantize_add_bias(c, a_scale, w_scale, bias, out_dtype):
    m, n = c.shape
    if a_scale.shape != (m,) or w_scale.shape != (n,) or (bias is not None and bias.shape != (n,)):
        raise ValueError("Expected one activation scale per row and one weight scale and bias per column")
    if m and n and supports_inference_kernels(c.device):
        y = torch.empty((m, n), device=c.device, dtype=out_dtype)
        try:
            with kernel_device(c, a_scale, w_scale, bias):
                _dequantize[(m * triton.cdiv(n, 1024),)](
                    c.contiguous(), a_scale.contiguous(), w_scale.contiguous(),
                    None if bias is None else bias.contiguous(), y, n, 1024,
                )
            return y
        except torch.OutOfMemoryError:
            raise
        except optional_kernel_errors() as error:
            warnings.warn(f"Triton dequantization unavailable, falling back to PyTorch: {error}")
    y = c.float().mul_(a_scale[:, None]).mul_(w_scale)
    if bias is not None:
        y.add_(bias)
    return y.to(out_dtype)


class INT8Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        def parameter(shape, dtype):
            return nn.Parameter(torch.empty(shape, device=device, dtype=dtype), requires_grad=False)

        self.weight = parameter((out_features, in_features), torch.int8)
        self.weight_scale = parameter(out_features, torch.float32)
        self.bias = parameter(out_features, dtype) if bias else None

    def _can_int_mm(self, device):
        k, n = self.in_features, self.out_features
        return (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
                and k > 0 and n > 0 and k % 16 == n % 16 == 0 and hasattr(torch, "_int_mm"))

    def _float_linear(self, x, dtype):
        with torch.autocast(device_type=x.device.type, enabled=False):
            # For short sequences the cost of expanding a whole projection to FP32
            # dominates on Metal. Keep the activations in FP32 and fuse weight scaling.
            if (x.device.type == "mps" and not torch.is_grad_enabled()
                    and x.ndim and x.shape[-1] == self.in_features and 0 < x.numel() <= 256 * self.in_features
                    and (self.in_features, self.out_features) in _WINDOW
                    and self.weight.is_contiguous() and hasattr(torch, "_weight_int8pack_mm")):
                rows = x.reshape(-1, self.in_features).float().contiguous()
                try:
                    y = torch._weight_int8pack_mm(rows, self.weight, self.weight_scale.float().contiguous())
                except NotImplementedError:
                    pass  # Older PyTorch builds may only register the CPU kernel.
                else:
                    if self.bias is not None:
                        y.add_(self.bias.float())
                    return y.view(*x.shape[:-1], self.out_features).to(dtype)
            weight = self.weight.float().mul_(self.weight_scale[:, None])
            bias = None if self.bias is None else self.bias.float()
            return F.linear(x.float(), weight, bias).to(dtype)

    def forward_quantized(self, q, scale, out_shape, out_dtype=torch.bfloat16, *, gated_residual=None):
        """Project flat rowwise INT8 inputs and restore the leading batch/token dimensions."""
        m, k = q.shape
        n = self.out_features
        if k != self.in_features or scale.shape != (m,) or q.dtype != torch.int8:
            raise ValueError("Expected INT8 rows of in_features and one activation scale per row")
        gate, skip = gated_residual if gated_residual is not None else (None, None)
        if gated_residual is not None and (gate is None or skip is None):
            raise ValueError("gated_residual requires both gate and skip")
        fused_gate = (gate is not None and gate.ndim == 3 and tuple(out_shape) == (1, m)
                      and gate.size(0) == 1 and gate.size(2) == n and gate.size(1) > 0
                      and m % gate.size(1) == 0 and gate.stride(-1) == 1
                      and skip.shape == (1, m, n) and gate.dtype == skip.dtype == torch.bfloat16)
        config = _tile(m, k, n)
        key = (q.device.index, config, self.bias is not None, fused_gate)
        y = None
        if (m > 16 and n and k and n % 64 == k % 64 == 0 and out_dtype == torch.bfloat16
                and key not in _FAILED_GEMM and supports_inference_kernels(q.device)):
            bm, bn, bk, warps, stages, group = config
            y = torch.empty((m, n), device=q.device, dtype=out_dtype)
            g, r = (gate, skip.contiguous()) if fused_gate else (None, None)
            try:
                with kernel_device(q, scale, self.weight, self.weight_scale, self.bias, g, r):
                    _int8_gemm[(triton.cdiv(m, bm) * (n // bn),)](
                        q.contiguous(), self.weight, scale.contiguous(), self.weight_scale, self.bias, y,
                        m, n, k, g, r, g.stride(1) if fused_gate else 0, m // g.size(1) if fused_gate else 1,
                        bm, bn, bk, group, num_warps=warps, num_stages=stages,
                    )
            except torch.OutOfMemoryError:
                raise
            except optional_kernel_errors() as error:
                _FAILED_GEMM.add(key)
                warnings.warn(f"Fused INT8 GEMM unavailable, falling back to torch._int_mm: {error}")
                y = None
            else:
                if fused_gate:
                    return y.view(*out_shape, n)

        if y is None:
            if not self._can_int_mm(q.device):
                y = self._float_linear(q.float() * scale[:, None], out_dtype)
            else:
                if m <= 16:
                    q = F.pad(q, (0, 0, 0, 17 - m))
                acc = torch._int_mm(q.contiguous(), self.weight.t())[:m]
                y = dequantize_add_bias(acc, scale, self.weight_scale, self.bias, out_dtype)
        y = y.view(*out_shape, n)
        if gate is not None:
            chunks = gate.size(1) if gate.ndim == y.ndim == 3 else None
            if chunks and y.size(1) % chunks:
                chunks = None
            y = skip + apply_gate(y, gate, num_chunks=chunks)
        return y

    def forward(self, x):
        device = x.device.type
        dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else x.dtype
        if not self._can_int_mm(x.device):
            return self._float_linear(x, dtype)
        return self.forward_quantized(*quantize_rowwise(x.reshape(-1, x.size(-1))), x.shape[:-1], dtype)
