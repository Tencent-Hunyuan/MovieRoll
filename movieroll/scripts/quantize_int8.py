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

"""Convert a MovieRoll DiT to a single rowwise W8A8 safetensors file."""

import argparse
import json
import math
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from torch.nn import functional as F

from movieroll.models.transformers.modules.embed_layers import timestep_embedding
from movieroll.models.transformers.modules.triton_kernels.fused_int8 import PROJECTIONS, QUANTIZATION, quantize_rowwise


def _adaln_basis(checkpoint, rank):
    """Right singular vectors of the shared, post-SiLU timestep features."""
    def param(layer, name):
        return checkpoint.get_tensor(f"time_in.mlp.{layer}.{name}").float()

    steps = torch.tensor([1000., 800., 600., 400., 200., 150., 0.])
    times = torch.cat((torch.linspace(0, 1000, 1025), steps))
    x = timestep_embedding(times, param(0, "weight").size(1))
    for layer in (0, 2):
        x = F.silu(F.linear(x, param(layer, "weight"), param(layer, "bias")))
    if not 0 < rank <= min(x.shape):
        raise ValueError(f"adaln_rank must be between 1 and {min(x.shape)}")
    return torch.linalg.svd(x, full_matrices=False).Vh[:rank].contiguous()


def _mod_weight(key):
    return key.startswith("double_blocks.") and key.endswith((".img_mod.linear.weight", ".txt_mod.linear.weight"))


def _plan(checkpoint, basis=None):
    """Plan offsets from shapes alone so we can stream directly into the final file."""
    keys = set(checkpoint.keys())
    groups = {}
    for key in sorted(keys):
        parts = key.split(".")
        block = ".".join(parts[:2]) if parts[0] == "double_blocks" else ""
        groups.setdefault(block, {})[key] = [key]

    header = {"__metadata__": {"quantization": QUANTIZATION}}
    offset = 0

    def add(key, dtype, shape, size):
        nonlocal offset
        end = offset + math.prod(shape) * size
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end

    for block, tensors in groups.items():
        if block:
            for stream in ("img", "txt"):
                for suffix in ("weight", "bias"):
                    prefix = f"{block}.{stream}_attn_"
                    fused = f"{prefix}qkv.{suffix}"
                    separate = [f"{prefix}{q}.{suffix}" for q in "qkv"]
                    if keys.intersection(separate):
                        if fused in keys or not keys.issuperset(separate):
                            raise ValueError(f"Incomplete or duplicate QKV for {fused}")
                        tensors[fused] = separate
                        for key in separate:
                            del tensors[key]
        targets = {f"{block}.{name}.weight" for name in PROJECTIONS}
        for key, sources in tensors.items():
            shapes = [checkpoint.get_slice(k).get_shape() for k in sources]
            shape = shapes[0].copy()
            if len(sources) > 1:
                if shapes.count(shape) != 3:
                    raise ValueError(f"Mismatched QKV shapes for {key}")
                shape[0] *= 3
            if basis is not None and _mod_weight(key):
                shape[1] = basis.size(0)
            if key in targets:
                add(key, "I8", shape, 1)
                add(key + "_scale", "F32", shape[:1], 4)
            else:
                add(key, "BF16", shape, 2)
    if basis is not None:
        header["__metadata__"]["adaln_rank"] = str(basis.size(0))
        add("adaln_basis", "F32", list(basis.shape), 4)
    return groups, header


def _write_block(file, source, tensors, header, device, basis):
    # Reopen per block to release the previous file mapping.
    with safe_open(source, framework="pt") as checkpoint:
        for key, sources in tensors.items():
            chunks = [checkpoint.get_tensor(k) for k in sources]
            x = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
            if not x.is_floating_point():
                raise ValueError(f"Expected floating-point input for {key}")
            if basis is not None and _mod_weight(key):
                x = x.to(device=device, dtype=torch.float32) @ basis.T
            values = quantize_rowwise(x.to(device)) if header[key]["dtype"] == "I8" else (x.bfloat16(),)
            for value in values:
                file.write(memoryview(value.cpu().reshape(-1).view(torch.uint8).numpy()))


def convert(source, output, device, adaln_rank=128):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must differ")
    with safe_open(source, framework="pt") as checkpoint:
        keys = checkpoint.keys()
        metadata = checkpoint.metadata() or {}
        if metadata.get("quantization") == QUANTIZATION or any(k.endswith(".weight_scale") for k in keys):
            raise ValueError("Input is already quantized")
        if "adaln_basis" in keys or int(metadata.get("adaln_rank", 0)):
            raise ValueError("Input already has a folded AdaLN basis")
        basis = _adaln_basis(checkpoint, adaln_rank).to(device) if adaln_rank else None
        groups, header = _plan(checkpoint, basis)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        with path.open("wb") as file:
            file.write(struct.pack("<Q", len(raw)))
            file.write(raw)
            for tensors in groups.values():
                _write_block(file, source, tensors, header, device, basis)
            if basis is not None:
                file.write(memoryview(basis.cpu().view(torch.uint8).numpy()))
        path.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--adaln-rank", type=int, default=128, help="Shared AdaLN projection rank (0 disables folding)")
    args = parser.parse_args()
    source = args.input / "model.safetensors" if args.input.is_dir() else args.input
    output = args.output if args.output.suffix == ".safetensors" else args.output / "model.safetensors"
    if source.resolve() == output.resolve():
        parser.error("Input and output must differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    convert(source, output, args.device, args.adaln_rank)
    config = args.input / "config.json"
    if args.output.suffix != ".safetensors" and config.is_file() and output.parent.resolve() != args.input.resolve():
        shutil.copyfile(config, output.parent / "config.json")
    print(f"Wrote {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
