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

"""Single-sample distilled inference with pre-RoPE history and a packed text prefix."""

from functools import cache

import torch
from torch import nn

from movieroll.commons.constants import DISTILLED_54_SPEC, DISTILLED_TOKENS_PER_FRAME
from movieroll.commons.kernels import supports_inference_kernels
from movieroll.commons.parallel_states import get_sequence_parallel_state

from .attention_backends import _attention, _quantized_attention, _uses_hnd_layout


@cache
def _packed_kernels():
    # Training and CPU inference never import the optional projection kernels.
    from .triton_kernels import fused_int8, fused_streaming

    return fused_int8, fused_streaming


def prepare_packed_context(model, img, vec, txt, vec_txt, mask):
    """Prepare the modulation inputs and synchronize the text length once per window."""
    if model.training or torch.is_grad_enabled() or get_sequence_parallel_state():
        return None
    if not img.is_cuda or img.size(0) != 1 or img.dtype != torch.bfloat16:
        return None
    if (model.hidden_size, model.heads_num) != DISTILLED_54_SPEC[:2]:
        return None
    if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return None
    if img.size(1) != vec.size(1) * DISTILLED_TOKENS_PER_FRAME or not supports_inference_kernels(img.device):
        return None

    valid = 0
    if txt is not None:
        if vec_txt is None or vec_txt.size(1) != 1 or mask is None:
            return None
        valid = mask.sum(dtype=torch.int32).item()
        if not 0 < valid <= txt.size(1):
            return None
    if model.adaln_basis is None:
        vec = nn.functional.silu(vec)
        vec_txt = nn.functional.silu(vec_txt) if txt is not None else None
    return vec, vec_txt, valid


def _project_linear(layer, norm, x, shift, scale):
    int8, kernels = _packed_kernels()
    if isinstance(layer, int8.INT8Linear):
        return layer.forward_quantized(*kernels.affine_quantize(norm, x, shift, scale), x.shape[:-1])
    return layer(kernels.affine(norm, x, shift, scale))


def _finish_stream(x, output, params, proj, norm, mlp):
    int8, kernels = _packed_kernels()
    output = output.flatten(2).contiguous()
    if isinstance(proj, int8.INT8Linear):
        skip = proj.forward_quantized(*int8.quantize_rowwise(output.flatten(0, 1)), x.shape[:-1],
                                      gated_residual=(params[2], x))
    else:
        skip = kernels.add(proj(output), params[2], x)
    if (isinstance(mlp.fc1, int8.INT8Linear) and isinstance(mlp.fc2, int8.INT8Linear)
            and isinstance(mlp.act, nn.GELU) and mlp.act.approximate == "tanh"):
        hidden = _project_linear(mlp.fc1, norm, skip, params[3], params[4])
        return mlp.fc2.forward_quantized(*int8.gelu_quantize(hidden), skip.shape[:-1],
                                         gated_residual=(params[5], skip))
    update = mlp(kernels.affine(norm, skip, params[3], params[4]))
    return kernels.add(update, params[5], skip)


def forward_packed_block(block, img, txt, context, freqs_q, freqs_k, cache, cache_only, last, sparge=None):
    """Single-sample path. Keep pre-RoPE history and pack only valid text into attention."""
    _, kernels = _packed_kernels()
    vec, vec_txt, valid = context
    image = block.img_mod.linear(vec).chunk(6, dim=-1)
    pixels = _project_linear(block.img_attn_qkv, block.img_norm1, img, *image[:2])
    merge_text = not _quantized_attention()
    q, k, v, saved = kernels.qkpack(
        pixels, block.img_attn_q_norm, block.img_attn_k_norm, freqs_q, freqs_k, cache, cache_only, valid,
        merge_extra=merge_text, hnd=sparge is not None and _uses_hnd_layout(),
    )
    del pixels
    if cache_only:
        # No subsequent block or prediction consumes the final hidden state.
        if not last or any(
            not getattr(hook, "_movieroll_offload_hook", False) for hook in block._forward_hooks.values()
        ):
            img = _finish_stream(img, _attention(q, k, v), image, block.img_attn_proj, block.img_norm2, block.img_mlp)
        return img, None, saved

    text = block.txt_mod.linear(vec_txt).chunk(6, dim=-1)
    tokens = _project_linear(block.txt_attn_qkv, block.txt_norm1, txt, *text[:2])
    tq, tk, tv = tokens.unflatten(-1, (3, block.heads_num, -1)).unbind(2)
    tq = block.txt_attn_q_norm(tq)[:, :valid]
    k[:, -valid:].copy_(block.txt_attn_k_norm(tk)[:, :valid])
    v[:, -valid:].copy_(tv[:, :valid])
    past = k.size(1) - img.size(1) - valid
    # Text sees only the current window, and always runs dense under quantized backends.
    if past or not merge_text:
        output = _attention(q[:, :img.size(1)], k, v, text_valid=valid, sparge=sparge)
        txt_out = _attention(tq, k[:, past:], v[:, past:], text_query=True)
    else:
        q[:, img.size(1):].copy_(tq)
        output = _attention(q, k, v)
        txt_out = output[:, img.size(1):]
    txt_out = nn.functional.pad(txt_out, (0, 0, 0, 0, 0, txt.size(1) - valid))
    del q, k, v
    img = _finish_stream(img, output[:, :img.size(1)], image, block.img_attn_proj, block.img_norm2, block.img_mlp)
    txt = _finish_stream(txt, txt_out, text, block.txt_attn_proj, block.txt_norm2, block.txt_mlp)
    return img, txt
