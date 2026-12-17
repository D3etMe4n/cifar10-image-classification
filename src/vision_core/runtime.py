"""Runtime environment, seeding, device resolution, AMP, and hardware inspection."""

from __future__ import annotations

import os
import platform
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch


@dataclass(frozen=True)
class HardwareInfo:
    """Snapshot of the active compute hardware and software stack."""

    os_name: str
    python_version: str
    torch_version: str
    polars_version: str
    device_type: str
    device_name: str
    cpu_count: int
    ram_gb: float
    cuda_available: bool
    cuda_version: str | None
    gpu_memory_gb: float | None
    amp_enabled: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class RuntimeContext:
    """Resolved execution context shared across training and evaluation."""

    device: torch.device
    use_amp: bool
    amp_dtype: torch.dtype
    seed: int
    hardware: HardwareInfo


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = torch.cuda.is_available()

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)


def _mps_is_available() -> bool:
    """Return True if Apple MPS backend is available in this PyTorch build."""
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve an execution device from preference ('auto', 'cpu', 'cuda[:idx]', 'mps')."""
    pref = preference.strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if pref == "cpu":
        return torch.device("cpu")

    if pref == "cuda" or pref.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but CUDA is not available on this machine.")
        if ":" in pref:
            _, idx_str = pref.split(":", maxsplit=1)
            try:
                device_idx = int(idx_str)
            except ValueError as exc:
                raise ValueError(f"Invalid CUDA device specification: {preference!r}") from exc
            device_count = torch.cuda.device_count()
            if device_idx < 0 or device_idx >= device_count:
                raise RuntimeError(
                    f"CUDA device index {device_idx} out of range (available: {device_count})."
                )
            return torch.device(f"cuda:{device_idx}")
        return torch.device("cuda")

    if pref == "mps":
        if not _mps_is_available():
            raise RuntimeError("MPS device requested, but MPS is not available on this machine.")
        return torch.device("mps")

    raise ValueError(f"Unsupported device preference: {preference!r}")


def _read_ram_gb() -> float:
    """Read total system RAM in GiB from /proc/meminfo with safe fallbacks."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return round(kb / (1024 * 1024), 2)
        except (OSError, ValueError):
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / (1024**3), 2)
        except (OSError, ValueError):
            pass

    return 0.0


def _read_cpu_model() -> str:
    """Read CPU model name from /proc/cpuinfo with platform fallbacks."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    _, _, value = line.partition(":")
                    model = value.strip()
                    if model:
                        return model
        except OSError:
            pass

    return platform.processor() or platform.machine() or "Unknown CPU"


def get_hardware_info(device: torch.device, use_amp: bool) -> HardwareInfo:
    """Collect a hardware and library version snapshot for the active device."""
    cuda_available = bool(torch.cuda.is_available())
    cuda_version = torch.version.cuda if cuda_available else None
    cpu_model = _read_cpu_model()

    gpu_memory_gb: float | None = None
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev_idx)
        device_name = props.name
        gpu_memory_gb = round(props.total_memory / (1024**3), 2)
    elif device.type == "mps":
        device_name = f"Apple MPS ({cpu_model})"
    else:
        device_name = cpu_model

    return HardwareInfo(
        os_name=platform.platform(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        polars_version=pl.__version__,
        device_type=device.type,
        device_name=device_name,
        cpu_count=os.cpu_count() or 1,
        ram_gb=_read_ram_gb(),
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_memory_gb=gpu_memory_gb,
        amp_enabled=bool(use_amp and device.type == "cuda"),
    )


def build_runtime_context(
    device_pref: str = "auto",
    seed: int = 42,
    use_amp: bool | None = None,
    deterministic: bool = False,
) -> RuntimeContext:
    """Seed RNGs, resolve the compute device, configure AMP, and capture hardware info."""
    seed_everything(seed=seed, deterministic=deterministic)
    device = resolve_device(device_pref)
    amp_enabled = device.type == "cuda" and (use_amp is not False)
    amp_dtype = torch.float16 if amp_enabled else torch.float32
    hardware = get_hardware_info(device=device, use_amp=amp_enabled)
    return RuntimeContext(
        device=device,
        use_amp=amp_enabled,
        amp_dtype=amp_dtype,
        seed=seed,
        hardware=hardware,
    )


def get_dataloader_kwargs(
    device: torch.device,
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Return device-appropriate DataLoader keyword arguments."""
    if num_workers is not None and num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    cpu_count = os.cpu_count() or 0
    if device.type == "cuda":
        workers = min(4, cpu_count or 2) if num_workers is None else num_workers
        pin_memory = True
    else:
        workers = min(2, cpu_count) if num_workers is None else num_workers
        pin_memory = False

    return {
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": workers > 0,
    }
