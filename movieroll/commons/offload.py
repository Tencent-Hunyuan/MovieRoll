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
    """Check diffusers hook registries without importing private hook modules."""
    if module is None:
        return False
    for submodule in module.modules():
        registry = getattr(submodule, "_diffusers_hook", None)
        if registry is not None and registry.get_hook("group_offloading") is not None:
            return True
    return False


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
