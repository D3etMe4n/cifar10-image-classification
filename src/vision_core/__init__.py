"""Dataset-agnostic reusable computer vision engine built on Polars and PyTorch."""

from vision_core.runtime import (
    HardwareInfo,
    RuntimeContext,
    build_runtime_context,
    get_dataloader_kwargs,
    get_hardware_info,
    resolve_device,
    seed_everything,
)

__version__ = "0.1.0"

__all__ = [
    "HardwareInfo",
    "RuntimeContext",
    "__version__",
    "build_runtime_context",
    "get_dataloader_kwargs",
    "get_hardware_info",
    "resolve_device",
    "seed_everything",
]
