"""Device placement for the inference pipeline's model stages."""

from contextlib import ExitStack, contextmanager

import torch
from torch import nn


def get_gpu_memory(device=None):
    """Return the CUDA device's total VRAM in bytes."""
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.get_device_properties(device).total_memory


def is_group_offload_enabled(module):
    """Recognize synchronous block hooks and diffusers group offloading."""
    if module is None:
        return False
    if getattr(module, '_sync_block_offload', False):
        return True
    for submodule in module.modules():
        registry = getattr(submodule, "_diffusers_hook", None)
        if registry is not None and registry.get_hook("group_offloading") is not None:
            return True
    return False


def offload_blocks_synchronously(model, device):
    """Keep the original host weights instead of copying each block back after every call."""
    def onload(block, inputs):
        block.to(device, non_blocking=True)

    def restore(block, inputs, output):
        for param, host in zip(block.parameters(), block._host_weights):
            param.data = host

    for child in model.children():
        if child is not model.double_blocks:
            child.to(device)
    for block in model.double_blocks:
        block._host_weights = tuple(param.detach() for param in block.parameters())
        block.register_forward_pre_hook(onload)
        block.register_forward_hook(restore, always_call=True)
    model._sync_block_offload = True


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
