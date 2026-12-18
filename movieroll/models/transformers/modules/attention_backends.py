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

"""Backend selection and dense, quantized and sparse attention dispatch."""

import functools
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from movieroll.utils.flash_attn_no_pad import fa3_output

EVENT_TRANSITION_DENSE_WINDOWS = 2
_fa3_kernels = None
_fa2_kernels = None


def _load_fa3():
    """Return (flash_attn_func, flash_attn_varlen_func) from FlashAttention-3, importing on first call."""
    global _fa3_kernels
    if _fa3_kernels is None:
        try:
            from flash_attn_interface import flash_attn_func as func
            from flash_attn_interface import flash_attn_varlen_func as varlen_func
        except Exception as e:
            raise ImportError(
                "attention backend 'fa3' needs FlashAttention-3 (flash_attn_interface), which requires a "
                "Hopper GPU (sm90); install it as described in the README"
            ) from e
        _fa3_kernels = (func, varlen_func)
    return _fa3_kernels


def _load_fa2():
    global _fa2_kernels
    if _fa2_kernels is None:
        try:
            from flash_attn import flash_attn_func, flash_attn_varlen_func
        except Exception as e:
            raise ImportError("attention backend 'fa2' needs a working FlashAttention-2 installation") from e
        _fa2_kernels = (flash_attn_func, flash_attn_varlen_func)
    return _fa2_kernels


ATTENTION_BACKENDS = ("auto", "fa3", "fa2", "sdpa", "sage", "sparge")
# Training callers that do not select a backend keep using FA3.
_attention_backend = "fa3"
_sparge_topk = 0.35
_sparge_mode = "stable"

# Local layers with high error at 15% on the 54-block distilled model.
_SENSITIVE_LAYERS = {6, 26, 29, 30, 35, 36, 37, 38, 39, 40, 41, 46, 47}


@dataclass(frozen=True)
class SpargePolicy:
    topk: float
    sink_tokens: int = 0
    chunk_tokens: int = 0


def sparge_policy(index, depth, full_history, sink_tokens, chunk_tokens, event_transition):
    """Only noisy image queries opt into sparsity. None keeps cache writes and rebuilds dense."""
    if _attention_backend != "sparge":
        return None
    if _sparge_mode == "uniform":
        return SpargePolicy(_sparge_topk)
    if event_transition:
        return None
    if depth != 54:
        return SpargePolicy(_sparge_topk, sink_tokens, chunk_tokens)
    if index < full_history:
        return SpargePolicy(0.50 if index in (0, full_history - 1) else 0.35, sink_tokens)
    return SpargePolicy(0.35 if index in _SENSITIVE_LAYERS else 0.15, sink_tokens, chunk_tokens)


def _protect_blocks(mask, q_len, k_len, text_valid, bq, bk, policy):
    past = k_len - text_valid - q_len
    if text_valid:
        mask[..., (k_len - text_valid) // bk:] = True
    if past > 0 and policy.sink_tokens:
        mask[..., :(min(past, policy.sink_tokens) + bk - 1) // bk] = True
    chunk = policy.chunk_tokens
    if chunk:
        # The first window may include an extra anchor frame. Boundary tiles see both chunks.
        start = 0
        for end in range(min(q_len, chunk + q_len % chunk), q_len + 1, chunk):
            mask[..., start // bq:(end + bq - 1) // bq,
                 (past + start) // bk:(past + end + bk - 1) // bk] = True
            start = end


@functools.lru_cache(maxsize=None)
def _can_run_flash_attention(name, device):
    """Check both streaming kernels on the selected GPU before we load model weights."""
    try:
        dense, varlen = _load_fa3() if name == "fa3" else _load_fa2()
        with torch.cuda.device(device), torch.no_grad():
            q = torch.zeros((1, 1, 1, 64), dtype=torch.bfloat16, device=device)
            cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
            dense(q, q, q, causal=False)
            packed = q.squeeze(0)
            varlen(
                packed, packed, packed, cu_seqlens_q=cu, cu_seqlens_k=cu,
                max_seqlen_q=1, max_seqlen_k=1, causal=False,
            )
            torch.cuda.synchronize(device)
    except Exception:
        return False
    return True


def _dense_backend(device):
    if torch.device(device).type != "cuda":
        return "sdpa"
    if torch.cuda.get_device_capability(device)[0] == 9 and _can_run_flash_attention("fa3", device):
        return "fa3"
    return "fa2" if _can_run_flash_attention("fa2", device) else "sdpa"


def resolve_attention_backend(name):
    """Resolve auto for the current CUDA device and validate explicit backends."""
    if name not in ATTENTION_BACKENDS:
        raise ValueError(f"attention backend must be one of {ATTENTION_BACKENDS}, got {name!r}")
    if name == "auto":
        if not torch.cuda.is_available():
            return "sdpa"
        device = torch.device("cuda", torch.cuda.current_device())
        return _dense_backend(device)
    if name == "sparge":
        try:
            from spas_sage_attn import core  # noqa: F401
        except (ImportError, OSError) as e:
            raise ImportError("--attention-backend sparge needs a working SpargeAttn (spas_sage_attn) build") from e
    if name == "sage":
        try:
            from sageattention import sageattn  # noqa: F401
        except (ImportError, OSError) as e:
            raise ImportError("--attention-backend sage needs the `sageattention` package (SageAttention 2)") from e
    if name == "fa3":
        _load_fa3()
    if name == "fa2":
        _load_fa2()
    return name


def set_attention_backend(name, sparge_topk=0.35, sparge_mode="stable"):
    """Select the streaming backend and the fraction of KV blocks retained by SpargeAttn."""
    global _attention_backend, _sparge_topk, _sparge_mode
    if sparge_mode not in ("stable", "uniform"):
        raise ValueError("--sparge-mode must be stable or uniform")
    if not 0 < sparge_topk <= 1:
        raise ValueError("--sparge-topk must be in (0, 1]")
    _attention_backend = resolve_attention_backend(name)
    _sparge_topk = sparge_topk
    _sparge_mode = sparge_mode
    return _attention_backend


@functools.lru_cache(maxsize=1)
def _optional_sageattn():
    try:
        from sageattention import sageattn
    except (ImportError, OSError):
        return None
    return sageattn


def _sparge_attention(query, key, value, text_valid, policy):
    with torch.cuda.device(query.device):
        if policy is None or min(query.size(1), key.size(1)) < 128:
            sageattn = _optional_sageattn()
            if sageattn is None:
                backend = _dense_backend(query.device)
                if backend != "sdpa" and query.dtype == torch.float32:
                    return _dense_attention(query.bfloat16(), key.bfloat16(), value.bfloat16(), backend).float()
                return _dense_attention(query, key, value, backend)
            cast = query.dtype == torch.float32
            q, k, v = (x.bfloat16() for x in (query, key, value)) if cast else (query, key, value)
            hnd = tuple(x.transpose(1, 2) for x in (q, k, v))
            if all(x.is_contiguous() for x in hnd):
                out = sageattn(*hnd, tensor_layout="HND", is_causal=False).transpose(1, 2)
            else:
                out = sageattn(q.contiguous(), k.contiguous(), v.contiguous(),
                               tensor_layout="NHD", is_causal=False)
            return out.float() if cast else out
        return _sparge_kernel(query, key, value, text_valid, policy)


def _resolve_sparge_v_kernel(core, arch):
    """Return the sparse kernel and its matching V quantization scale (None for FP16 V)."""
    if arch < (8, 9):
        name = "qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold"
        scale = None
    elif arch == (9, 0):
        name = "qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90"
        scale = 448.0
    elif getattr(core, "SAGE2PP_ENABLED", False):
        name = "qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold"
        scale = 2.25
    else:
        name = "qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold"
        scale = 448.0
    kernel = getattr(getattr(core, "qattn", None), name, None)
    if not callable(kernel):
        raise RuntimeError(
            f"Incompatible spas_sage_attn build for SM{arch[0]}{arch[1]}: missing qattn.{name}"
        )
    return kernel, scale


def _sparge_kernel(query, key, value, text_valid, policy):
    from spas_sage_attn import core

    arch = torch.cuda.get_device_capability(query.device)
    kernel, scale = _resolve_sparge_v_kernel(core, arch)
    k_len = key.size(1)
    q, k = (x.transpose(1, 2).contiguous() for x in (query, key))
    # The Hopper kernel has the opposite tile orientation.
    bq, bk = (64, 128) if arch == (9, 0) else (128, 64)
    mask, qi, qs, ki, ks = core.get_block_map_meansim_fuse_quant(
        q, k, k.mean(dim=2, keepdim=True), BLKQ=bq, BLKK=bk, simthreshd1=-0.1,
        cdfthreshd=None, topk=policy.topk, return_lut=False,
    )
    _protect_blocks(mask, query.size(1), k_len, text_valid, bq, bk, policy)
    lut, counts = core.block_map_lut_triton(mask)
    v = value.transpose(1, 2).to(dtype=torch.float16, memory_format=torch.contiguous_format).contiguous()
    batch, heads, _, dim = v.shape
    threshold = core.hyperparameter_check(50, heads, q.device)
    out = torch.empty_like(q)
    args = (out, lut, counts, threshold, qs, ks)
    flags = (1, False, 1, dim ** -0.5, 0)  # HND, non-causal, per-block QK, no LSE
    # Some Sparge extensions launch on the default stream even when their caller does not.
    current = torch.cuda.current_stream(q.device)
    default = torch.cuda.default_stream(q.device)
    cross_stream = current != default
    if cross_stream:
        default.wait_stream(current)
        for tensor in (v, qi, ki, *args):
            tensor.record_stream(default)
        # Allocate and consume the temporary V buffers on the same stream as the C++ kernels.
        torch.cuda.set_stream(default)
    try:
        if scale is None:
            kernel(qi, ki, v, *args, *flags)
        else:
            vt = v.new_empty(batch, heads, dim, (k_len + 127) // 128 * 128)
            core.fused.transpose_pad_permute_cuda(v, vt, 1)
            del v
            vf = torch.empty_like(vt, dtype=torch.float8_e4m3fn)
            vs = torch.empty((batch, heads, dim), device=vt.device, dtype=torch.float32)
            core.fused.scale_fuse_quant_cuda(vt, vf, vs, k_len, scale, 1)
            kernel(qi, ki, vf, *args, vs, *flags)
    finally:
        if cross_stream:
            torch.cuda.set_stream(current)
            current.wait_stream(default)
    return out.transpose(1, 2)


def _dense_attention(query, key, value, backend):
    if backend == "sdpa":
        return F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), is_causal=False,
        ).transpose(1, 2)
    dense, _ = _load_fa2() if backend == "fa2" else _load_fa3()
    return fa3_output(dense(query, key, value, causal=False))


def _uses_hnd_layout():
    return _attention_backend == "sparge"


def _quantized_attention():
    return _attention_backend in ("sage", "sparge")


def _attention(query, key, value, *, text_valid=0, text_query=False, sparge=None):
    """Image queries may use quantized attention. Text always sees dense current-window KV."""
    if text_query and _quantized_attention():
        with torch.autocast("cuda", enabled=False):
            out = _dense_attention(query.bfloat16(), key.bfloat16(), value.bfloat16(),
                                   _dense_backend(query.device))
        return out.to(query.dtype)
    if _attention_backend == "sparge":
        return _sparge_attention(query, key, value, text_valid, sparge)
    if _attention_backend == "sage":
        from sageattention import sageattn
        return sageattn(query, key, value, tensor_layout="NHD", is_causal=False)
    return _dense_attention(query, key, value, _attention_backend)


def _attention_varlen(query, key, value, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                      text_lengths=None, text_query=False, sparge=None):
    """Attention over packed sequences. Quantized inference has few sequences per call."""
    if _quantized_attention() or _attention_backend == "sdpa":
        bounds_q, bounds_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        parts = []
        for i, (q0, q1, k0, k1) in enumerate(zip(bounds_q, bounds_q[1:], bounds_k, bounds_k[1:])):
            if q1 > q0:
                parts.append(_attention(
                    query[None, q0:q1], key[None, k0:k1], value[None, k0:k1],
                    text_valid=text_lengths[i] if text_lengths is not None else 0, text_query=text_query, sparge=sparge,
                )[0])
        return torch.cat(parts, dim=0) if parts else query[:0]
    if _attention_backend == "fa2":
        _, flash_attn_varlen_func = _load_fa2()
        return flash_attn_varlen_func(
            query, key, value, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False,
        )
    _, flash_attn_varlen_func_v3 = _load_fa3()
    return fa3_output(flash_attn_varlen_func_v3(
        query, key, value,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        causal=False,
    ))
