"""Colab detection, dependency bootstrap, workspace setup, and hardware formatting."""

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vision_core.runtime import HardwareInfo

DEFAULT_REPO_URL = "https://github.com/D3etMe4n/cifar10-image-classification.git"

COLAB_LIGHT_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("polars", "polars>=1.15"),
    ("pydantic", "pydantic>=2.9"),
    ("yaml", "pyyaml>=6.0"),
    ("typer", "typer>=0.12"),
    ("rich", "rich>=13.9"),
    ("huggingface_hub", "huggingface-hub>=0.26"),
    ("hatchling", "hatchling"),
    ("editables", "editables>=0.3,<1"),
)


def is_colab() -> bool:
    """Return True when executing inside a Google Colaboratory runtime."""
    return "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))


def run_command(
    cmd: Sequence[str],
    *,
    cwd: Path | str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and echo captured output if it exits non-zero."""
    cmd_list = list(cmd)
    proc = subprocess.run(
        cmd_list,
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        print(f"Command failed: {' '.join(cmd_list)}")
        if proc.stdout:
            print(f"--- stdout ---\n{proc.stdout}")
        if proc.stderr:
            print(f"--- stderr ---\n{proc.stderr}")
        raise subprocess.CalledProcessError(
            proc.returncode,
            cmd_list,
            output=proc.stdout,
            stderr=proc.stderr,
        )
    return proc


def find_missing_colab_dependencies(
    dependencies: Sequence[tuple[str, str]] = COLAB_LIGHT_DEPENDENCIES,
) -> list[str]:
    """Return pip requirement strings for lightweight/build packages not yet installed."""
    return [spec for mod_name, spec in dependencies if importlib.util.find_spec(mod_name) is None]


def install_colab_dependencies(
    repo_dir: Path | str,
    *,
    python_executable: str | None = None,
    dependencies: Sequence[tuple[str, str]] = COLAB_LIGHT_DEPENDENCIES,
    install_editable: bool = True,
) -> list[list[str]]:
    """Install missing lightweight/build packages and the editable package on Colab."""
    py = python_executable or sys.executable
    repo_path = Path(repo_dir).resolve()
    executed: list[list[str]] = []

    missing = find_missing_colab_dependencies(dependencies)
    if missing:
        deps_cmd = [py, "-m", "pip", "install", *missing]
        run_command(deps_cmd)
        executed.append(deps_cmd)

    if install_editable:
        editable_cmd = [
            py,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            "--no-deps",
            "--ignore-requires-python",
            "-e",
            ".",
        ]
        run_command(editable_cmd, cwd=repo_path)
        executed.append(editable_cmd)

    return executed


def setup_workspace(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: Path | str = Path("."),
    use_drive: bool = False,
    drive_subdir: str = "CIFAR10_Assignment",
    drive_root: Path | str = Path("/content/drive/MyDrive"),
    sync_repo: bool = False,
) -> dict[str, Path]:
    """Configure local or Google Colab/Drive workspace paths for data, artifacts, and results."""
    repo_path = Path(repo_dir).resolve()

    if is_colab():
        if not repo_path.exists() and repo_url:
            run_command(["git", "clone", repo_url, str(repo_path)], check=True)
        elif sync_repo and (repo_path / ".git").exists():
            run_command(["git", "-C", str(repo_path), "pull", "--ff-only"], check=False)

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


def unassign_colab_runtime(wait_seconds: float = 0.0) -> bool:
    """Flush writes and unassign the Google Colab runtime to release compute units."""
    if not is_colab():
        return False

    if hasattr(os, "sync"):
        os.sync()

    if wait_seconds > 0:
        time.sleep(wait_seconds)

    colab_runtime = importlib.import_module("google.colab.runtime")
    colab_runtime.unassign()
    return True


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
