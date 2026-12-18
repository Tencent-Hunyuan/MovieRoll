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

"""Builders for the transformer and the text encoder.

Weight loading is strict: the checkpoint must exist, must be a .safetensors file, and must match the model
key for key. The single exception is `vision_in.*`, the I2V vision tower, which only the ACS score models
build (`dmd.score_mode: acs`): a model that does not build it has those keys dropped, and the drop is
logged. Anything else missing or unexpected raises.
"""

import math
import os
from contextlib import ExitStack

import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor

from movieroll.commons.constants import INT8_QUANTIZATION
from movieroll.models.text_encoders import TextEncoder
from movieroll.models.transformers.model_configs import load_model

# Checkpoint keys MovieRoll builds only on request: the I2V vision tower, which the ACS score models use to
# read the anchor frame's SigLIP tokens. Dropped for every model that does not build them.
OPTIONAL_CHECKPOINT_KEY_PREFIXES = ("vision_in.",)


def _log(logger, message):
    if logger is not None:
        logger.info(message)
    else:
        print(message)


def _checkpoint_layout(path, *, allow_inference_only=True):
    """Detect W8A8 projections and the shared AdaLN basis independently."""
    if os.path.isdir(path):
        path = os.path.join(path, "model.safetensors")
    if not os.path.isfile(path) or not str(path).endswith(".safetensors"):
        return False, 0
    with safe_open(path, framework="pt") as checkpoint:
        metadata = checkpoint.metadata() or {}
        keys = checkpoint.keys()
        int8 = metadata.get("quantization") == INT8_QUANTIZATION or any(k.endswith(".weight_scale") for k in keys)
        rank = int(metadata.get("adaln_rank", 0))
        if not allow_inference_only and (int8 or rank or "adaln_basis" in keys):
            raise ValueError(
                "INT8 W8A8 and folded AdaLN checkpoints are inference-only. "
                f"Use floating-point DiT weights for training: {path}"
            )
        if "adaln_basis" in keys:
            shape = checkpoint.get_slice("adaln_basis").get_shape()
            if len(shape) != 2 or not shape[0] or (rank and rank != shape[0]):
                raise ValueError(f"Invalid adaln_basis shape {shape} for rank {rank}")
            rank = shape[0]
        elif rank:
            raise ValueError("Folded AdaLN checkpoint is missing adaln_basis")
        return int8, rank


def is_int8_checkpoint(path):
    return _checkpoint_layout(path)[0]


def is_inference_checkpoint(path):
    return any(_checkpoint_layout(path))


def validate_training_checkpoint(path):
    """Check the header before allocating a training model or loading optimizer state."""
    _checkpoint_layout(path, allow_inference_only=False)


def _prepare_inference_layers(model, int8, rank):
    if int8:
        from movieroll.models.transformers.modules.triton_kernels.fused_int8 import INT8Linear, PROJECTIONS

    if rank:
        model.adaln_basis = torch.empty(rank, model.hidden_size, dtype=torch.float32,
                                        device=next(model.parameters()).device)
    for block in model.double_blocks:
        if rank:
            for mod in (block.img_mod, block.txt_mod):
                weight = mod.linear.weight
                # The transformer applies SiLU once, before the shared projection.
                mod.act = torch.nn.Identity()
                mod.linear = torch.nn.Linear(
                    rank, weight.size(0), bias=mod.linear.bias is not None, device=weight.device, dtype=weight.dtype,
                )
        if not int8:
            continue
        for name in PROJECTIONS:
            layer = block.get_submodule(name)
            if isinstance(layer, torch.nn.Linear):
                block.set_submodule(name, INT8Linear(
                    layer.in_features, layer.out_features, layer.bias is not None,
                    device=layer.weight.device, dtype=layer.weight.dtype,
                ))


def build_meta_transformer(model_type, factor_kwargs):
    # Some layers (e.g. ByT5Mapper) use the default device instead of the factory kwargs.
    with torch.device("meta"):
        return load_model(model_type, {**factor_kwargs, "device": torch.device("meta")})


def _shard_checkpoint_tensors(module, state_dict, prefix, *args):
    """Run at the owning layer, after the parent block has fused legacy Q/K/V projections."""
    for name, param in module.named_parameters(recurse=False):
        if not isinstance(param, DTensor):
            continue
        key = prefix + name
        tensor = state_dict.get(key)
        if tensor is None or tensor.shape != param.shape:
            continue  # Let strict load_state_dict report missing keys and global shape mismatches.
        # FSDP2 shards dim 0 over the last mesh axis, including on (replicate, shard) meshes.
        mesh = param.device_mesh
        width = math.ceil(tensor.size(0) / mesh.size(-1))
        start = mesh.get_local_rank(-1) * width
        shard = torch.empty_like(param)
        shard.to_local().copy_(tensor[start:start + width])
        state_dict[key] = shard


def _load_by_block(model, path, keys):
    """Bound the resident FP32 checkpoint mapping to one block at a time."""
    def load(module, prefix, names):
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            module.load_state_dict({key.removeprefix(prefix): checkpoint.get_tensor(key) for key in names})

    for index, block in enumerate(model.double_blocks):
        prefix = f"double_blocks.{index}."
        names = {key for key in keys if key.startswith(prefix)}
        load(block, prefix, names)
        keys -= names
    other = torch.nn.ModuleDict({name: child for name, child in model.named_children() if name != "double_blocks"})
    for name, buffer in model.named_buffers(recurse=False):
        other.register_buffer(name, buffer)
    load(other, "", keys)


def load_hunyuan_state_dict(
    model, dit_model_name_or_path, logger=None, *, by_block=False, target_device=None, allow_inference_only: bool = True,
):
    """Strictly load a .safetensors checkpoint into `model`.

    Drops (and logs) only the OPTIONAL_CHECKPOINT_KEY_PREFIXES keys this `model` does not declare; every
    other missing or unexpected key raises.
    Never compare the key sets before the call: the streaming blocks merge separate attn_q / attn_k / attn_v
    into attn_qkv inside their `_load_from_state_dict` hook, so a separate-qkv checkpoint looks mismatched.
    strict=True checks key sets and shapes, never dtype, so the dtype the model was built with wins.
    For a meta-initialized FSDP2 model, pass the local shard device as `target_device`.
    """
    if not os.path.isfile(dit_model_name_or_path):
        raise FileNotFoundError(f"transformer checkpoint not found: {dit_model_name_or_path}")
    if not str(dit_model_name_or_path).endswith(".safetensors"):
        raise ValueError(
            f"transformer checkpoint must be a .safetensors file, got: {dit_model_name_or_path}"
        )

    int8, rank = _checkpoint_layout(dit_model_name_or_path, allow_inference_only=allow_inference_only)
    if int8 or rank:
        _prepare_inference_layers(model, int8, rank)
        if target_device is not None or next(model.parameters()).is_meta:
            model.to_empty(device=target_device if target_device is not None else "cpu")
    elif target_device is not None:
        model.to_empty(device=target_device)
        by_block = True

    # Asking whether this model declares the optional keys is not the forbidden key-set pre-check: it
    # decides nothing about the merged qkv names, and strict=True still judges every other key.
    model_keys = set(model.state_dict())
    with safe_open(dit_model_name_or_path, framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        dropped = {key for key in keys if key.startswith(OPTIONAL_CHECKPOINT_KEY_PREFIXES) and key not in model_keys}
        if dropped:
            _log(logger, f"[load] dropped {len(dropped)} checkpoint keys unused by this model: {sorted(dropped)}")
        if not by_block:
            state_dict = {key: checkpoint.get_tensor(key) for key in keys if key not in dropped}

    if by_block:
        with ExitStack() as hooks:
            if target_device is not None:
                for module in model.modules():
                    if any(isinstance(p, DTensor) for p in module.parameters(recurse=False)):
                        hooks.enter_context(module.register_load_state_dict_pre_hook(_shard_checkpoint_tensors))
            _load_by_block(model, dit_model_name_or_path, set(keys) - dropped)
    else:
        model.load_state_dict(state_dict, strict=True)
    return model


def load_transformer(
    model_type,
    dit_model_name_or_path,
    factor_kwargs=None,
    logger=None,
    *,
    by_block=False,
    allow_inference_only: bool = True,
):
    target_device = None
    if not allow_inference_only:
        validate_training_checkpoint(dit_model_name_or_path)
    if by_block or (allow_inference_only and is_inference_checkpoint(dit_model_name_or_path)):
        transformer = build_meta_transformer(model_type, factor_kwargs or {})
        target_device = "cpu" if by_block else (factor_kwargs or {}).get("device")
    else:
        transformer = load_model(model_type, factor_kwargs)
    return load_hunyuan_state_dict(
        transformer, dit_model_name_or_path, logger=logger, by_block=by_block, target_device=target_device,
        allow_inference_only=allow_inference_only,
    )


def load_text_encoder(
    text_encoder_path,
    max_length,
    prompt_template,
    prompt_template_video,
    device,
    text_encoder_precision="fp16",
    logger=None,
    load_in_target_dtype=False,
):
    """Build the Qwen2.5-VL text encoder with the values MovieRoll was trained with.

    TextEncoder exposes those values as parameters, so pinning them here stops an entry point from silently
    changing the conditioning (by turning `use_attention_mask` off, in particular). Both prompt templates are
    required: they carry the `crop_start` that trims the chat prefix off the hidden states.
    """
    text_encoder = TextEncoder(
        text_encoder_type="llm",
        text_encoder_path=text_encoder_path,
        max_length=max_length,
        text_encoder_precision=text_encoder_precision,
        load_in_target_dtype=load_in_target_dtype,
        tokenizer_path=text_encoder_path,
        prompt_template=prompt_template,
        prompt_template_video=prompt_template_video,
        hidden_state_skip_layer=2,
        # the values MovieRoll was trained with; do not expose them
        use_attention_mask=True,
        apply_final_norm=False,
        reproduce=False,
        logger=logger,
        device=device,
    )
    return text_encoder


def get_no_split_modules(transformer):
    from movieroll.models.transformers.score_transformer import MovieRollScoreTransformer
    from movieroll.models.transformers.movieroll_transformer import MovieRollDiffusionTransformer
    if isinstance(transformer, MovieRollScoreTransformer):
        from movieroll.models.transformers.score_transformer import MMDoubleStreamBlock
        return (MMDoubleStreamBlock,)
    if isinstance(transformer, MovieRollDiffusionTransformer):
        from movieroll.models.transformers.movieroll_transformer import MMDoubleStreamBlock
        return (MMDoubleStreamBlock,)
    else:
        raise ValueError(f"Unsupported transformer type: {type(transformer)}")
