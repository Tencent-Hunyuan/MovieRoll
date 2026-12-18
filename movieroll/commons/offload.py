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

"""Device placement for the inference pipeline's model stages."""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch import nn


def get_gpu_memory(device=None):
    """Return the CUDA device's total VRAM in bytes."""
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.get_device_properties(device).total_memory


def is_group_offload_enabled(module):
    """Recognize native block hooks and diffusers group offloading."""
    if module is None:
        return False
    if getattr(module, "_sync_block_offload", False) or getattr(module, "_async_block_offload", False):
        return True
    for submodule in module.modules():
        registry = getattr(submodule, "_diffusers_hook", None)
        if registry is not None and registry.get_hook("group_offloading") is not None:
            return True
    return False


def _move_non_blocks(model, device):
    for name, buffer in model.named_buffers(recurse=False):
        setattr(model, name, buffer.to(device))
    for child in model.children():
        if child is not model.double_blocks:
            child.to(device)


def _blocks_for_offload(model):
    if is_group_offload_enabled(model):
        raise RuntimeError("Group offload is already installed on this model")
    blocks = model.double_blocks
    if not blocks:
        raise ValueError("Block offload requires at least one transformer block")
    if model.training:
        raise RuntimeError("Call eval() before installing block offload")
    return blocks


def _offload_hook(fn):
    """Mark hooks that restore weights without consuming the block output."""
    fn._movieroll_offload_hook = True
    return fn


def offload_blocks_synchronously(model, device):
    """Keep the original host weights instead of copying each block back after every call."""
    def onload(block, inputs):
        _require_inference(block, inputs)
        block.to(device, non_blocking=True)

    @_offload_hook
    def restore(block, inputs, output):
        for param, host in zip(block.parameters(), block._host_weights):
            param.data = host

    blocks = _blocks_for_offload(model)
    model.register_forward_pre_hook(_require_inference)
    _move_non_blocks(model, device)
    for block in blocks:
        block._host_weights = tuple(param.detach() for param in block.parameters())
        block.register_forward_pre_hook(onload)
        block.register_forward_hook(restore, always_call=True)
    model._sync_block_offload = True


def _require_inference(module, inputs):
    if module.training or torch.is_grad_enabled():
        raise RuntimeError("Block offload requires eval mode and disabled gradients")


class _BlockSlot:
    """One packed weight buffer. CPU reuse waits for DMA, GPU reuse waits for compute."""

    def __init__(self, params, stream, stage):
        self.stream = stream
        self.ready = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        self.sizes = [(p.nbytes + 15) // 16 * 16 for p in params]
        self.weights = torch.empty(sum(self.sizes), dtype=torch.uint8, device=stream.device)
        self.weights.record_stream(stream)
        self.views = self._views(self.weights, params)
        self.staging = torch.empty_like(self.weights, device="cpu", pin_memory=True) if stage else None
        if stage:
            self.staging_views = self._views(self.staging, params)

    def _views(self, buffer, params):
        return [part[:p.nbytes].view(p.dtype).view_as(p) for part, p in zip(buffer.split(self.sizes), params)]

    def pack(self, block):
        packed = torch.empty_like(self.weights, device="cpu", pin_memory=True)
        params = tuple(block.parameters())
        for param, view in zip(params, self._views(packed, params)):
            view.copy_(param.detach())
            param.data = view
        return packed

    def prefetch(self, source, block, inputs):
        _require_inference(block, inputs)
        if self.staging is not None:
            self.ready.synchronize()
            for view, param in zip(self.staging_views, source):
                view.copy_(param)
            source = self.staging
        self.stream.wait_event(self.consumed)
        with torch.cuda.stream(self.stream):
            self.weights.copy_(source, non_blocking=True)
            self.ready.record(self.stream)

    def acquire(self, block, inputs):
        _require_inference(block, inputs)
        current = torch.cuda.current_stream(self.weights.device)
        current.wait_event(self.ready)
        self.weights.record_stream(current)
        for param, view in zip(block.parameters(), self.views):
            param.data = view

    @_offload_hook
    def restore(self, block, inputs, output):
        self.consumed.record(torch.cuda.current_stream(self.weights.device))
        for param, host in zip(block.parameters(), block._host_weights):
            param.data = host


def offload_blocks_async(model, device, *, resident, stage):
    """Stream the DiT suffix one block ahead in both rollout and KV recomputation."""
    blocks = _blocks_for_offload(model)
    if resident == len(blocks):
        model.to(device)
        return
    if not 0 <= resident < len(blocks):
        raise ValueError(f"resident must be between 0 and {len(blocks)}, got {resident}")
    model.register_forward_pre_hook(_require_inference)
    _move_non_blocks(model, device)
    blocks[:resident].to(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    params = tuple(blocks[resident].parameters())
    slots = [_BlockSlot(params, stream, stage) for _ in range(2)]
    for index in range(resident, len(blocks)):
        block = blocks[index]
        slot = slots[index % 2]
        source = None if stage else slot.pack(block)
        block._host_weights = tuple(param.detach() for param in block.parameters())
        if stage:
            source = block._host_weights
        # With resident == 0, block 0 runs its own prefetch, then acquire, then block 1's prefetch.
        # Registration order matters because both transfers run on the same stream.
        blocks[max(index - 1, 0)].register_forward_pre_hook(partial(slot.prefetch, source))
        block.register_forward_pre_hook(slot.acquire)
        block.register_forward_hook(slot.restore, always_call=True)
    model._async_block_offload = True


@contextmanager
def auto_offload_model(models, device, enabled=True):
    """Keep the active models on the execution device for one inference stage."""
    if not enabled:
        yield
        return

    if models is None or isinstance(models, nn.Module):
        models = (models,)
    active = [model for model in models if model is not None and not is_group_offload_enabled(model)]
    if not active:
        yield
        return

    with ExitStack() as cleanup:
        cleanup.callback(torch.cuda.empty_cache)
        cpu = torch.device("cpu")
        for model in active:
            cleanup.callback(model.to, cpu)
            model.to(device)
        yield
