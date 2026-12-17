"""Colab detection, workspace persistence setup, and hardware summary formatting."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

from vision_core.runtime import HardwareInfo

DEFAULT_REPO_URL = "https://github.com/D3etMe4n/cifar10-image-classification.git"


def is_colab() -> bool:
    """Return True when executing inside a Google Colaboratory runtime."""
    return "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))


def setup_workspace(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: Path | str = Path("."),
    use_drive: bool = False,
    drive_subdir: str = "CIFAR10_Assignment",
    drive_root: Path | str = Path("/content/drive/MyDrive"),
) -> dict[str, Path]:
    """Configure local or Google Colab/Drive workspace paths for data, artifacts, and results."""
    repo_path = Path(repo_dir).resolve()

    if is_colab():
        if not repo_path.exists() and repo_url:
            subprocess.run(["git", "clone", repo_url, str(repo_path)], check=True)

        if use_drive:
            drive_mod = importlib.import_module("google.colab.drive")
            drive_mod.mount("/content/drive")
            base_dir = Path(drive_root) / drive_subdir
        else:
            base_dir = repo_path

        for subdir in (
            base_dir / "data" / "raw",
            base_dir / "data" / "splits",
            base_dir / "artifacts",
            base_dir / "results",
        ):
            subdir.mkdir(parents=True, exist_ok=True)
    else:
        base_dir = repo_path

    return {
        "repo_dir": repo_path,
        "data_dir": base_dir / "data",
        "raw_data_dir": base_dir / "data" / "raw",
        "splits_dir": base_dir / "data" / "splits",
        "artifacts_dir": base_dir / "artifacts",
        "results_dir": base_dir / "results",
    }


def format_hardware_markdown(hw: HardwareInfo) -> str:
    """Render a HardwareInfo snapshot as a Markdown summary table."""
    cuda_str = f"Available (CUDA {hw.cuda_version})" if hw.cuda_available else "Not available"
    gpu_mem_str = f"{hw.gpu_memory_gb:.2f} GiB" if hw.gpu_memory_gb is not None else "N/A"
    amp_str = "Enabled (FP16)" if hw.amp_enabled else "Disabled (FP32)"

    rows = [
        ("Operating System", hw.os_name),
        ("Python", hw.python_version),
        ("PyTorch", hw.torch_version),
        ("Polars", hw.polars_version),
        ("Active Device", hw.device_type.upper()),
        ("Accelerator / CPU", hw.device_name),
        ("CPU Threads", str(hw.cpu_count)),
        ("System RAM", f"{hw.ram_gb:.2f} GiB"),
        ("CUDA", cuda_str),
        ("GPU Memory", gpu_mem_str),
        ("Mixed Precision AMP", amp_str),
    ]
    lines = [
        "| Component | Value |",
        "| :--- | :--- |",
        *(f"| {component} | {value} |" for component, value in rows),
    ]
    return "\n".join(lines)
