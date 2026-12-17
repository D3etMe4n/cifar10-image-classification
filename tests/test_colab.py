"""Unit tests for cifar10_lab.colab helpers."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from cifar10_lab.colab import format_hardware_markdown, is_colab, setup_workspace
from vision_core.runtime import HardwareInfo


def test_is_colab_detection(monkeypatch) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    assert is_colab() is False

    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-2026-01")
    assert is_colab() is True

    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setitem(sys.modules, "google.colab", types.ModuleType("google.colab"))
    assert is_colab() is True


def test_setup_workspace_local(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)

    repo_dir = tmp_path / "repo"
    paths = setup_workspace(repo_dir=repo_dir, use_drive=True)

    assert paths == {
        "repo_dir": repo_dir.resolve(),
        "data_dir": repo_dir.resolve() / "data",
        "raw_data_dir": repo_dir.resolve() / "data" / "raw",
        "splits_dir": repo_dir.resolve() / "data" / "splits",
        "artifacts_dir": repo_dir.resolve() / "artifacts",
        "results_dir": repo_dir.resolve() / "results",
    }


def test_setup_workspace_colab_without_drive(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True)

    paths = setup_workspace(repo_dir=repo_dir, use_drive=False)

    assert paths["repo_dir"] == repo_dir.resolve()
    assert paths["raw_data_dir"] == repo_dir.resolve() / "data" / "raw"
    assert paths["splits_dir"] == repo_dir.resolve() / "data" / "splits"
    assert paths["artifacts_dir"] == repo_dir.resolve() / "artifacts"
    assert paths["results_dir"] == repo_dir.resolve() / "results"
    assert paths["raw_data_dir"].is_dir()
    assert paths["splits_dir"].is_dir()
    assert paths["artifacts_dir"].is_dir()
    assert paths["results_dir"].is_dir()


def test_setup_workspace_colab_with_drive(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab")
    mount_calls: list[str] = []

    google_pkg = types.ModuleType("google")
    colab_pkg = types.ModuleType("google.colab")
    drive_mod = types.ModuleType("google.colab.drive")

    def _mock_mount(mountpoint: str) -> None:
        mount_calls.append(mountpoint)

    drive_mod.mount = _mock_mount  # type: ignore[attr-defined]
    colab_pkg.drive = drive_mod  # type: ignore[attr-defined]
    google_pkg.colab = colab_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.colab", colab_pkg)
    monkeypatch.setitem(sys.modules, "google.colab.drive", drive_mod)

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True)
    drive_root = tmp_path / "MyDrive"

    paths = setup_workspace(
        repo_dir=repo_dir,
        use_drive=True,
        drive_subdir="CIFAR10_Test",
        drive_root=drive_root,
    )

    assert mount_calls == ["/content/drive"]
    expected_base = drive_root / "CIFAR10_Test"
    assert paths["repo_dir"] == repo_dir.resolve()
    assert paths["data_dir"] == expected_base / "data"
    assert paths["raw_data_dir"] == expected_base / "data" / "raw"
    assert paths["splits_dir"] == expected_base / "data" / "splits"
    assert paths["artifacts_dir"] == expected_base / "artifacts"
    assert paths["results_dir"] == expected_base / "results"
    assert paths["artifacts_dir"].is_dir()
    assert paths["results_dir"].is_dir()


def test_format_hardware_markdown_cpu_and_cuda() -> None:
    cpu_hw = HardwareInfo(
        os_name="Linux-6.8",
        python_version="3.12.0",
        torch_version="2.6.0",
        polars_version="1.15.0",
        device_type="cpu",
        device_name="AMD Ryzen 5",
        cpu_count=12,
        ram_gb=23.0,
        cuda_available=False,
        cuda_version=None,
        gpu_memory_gb=None,
        amp_enabled=False,
    )
    cpu_md = format_hardware_markdown(cpu_hw)
    assert "| Active Device | CPU |" in cpu_md
    assert "| CUDA | Not available |" in cpu_md
    assert "| GPU Memory | N/A |" in cpu_md
    assert "| Mixed Precision AMP | Disabled (FP32) |" in cpu_md

    gpu_hw = HardwareInfo(
        os_name="Linux-6.1",
        python_version="3.12.0",
        torch_version="2.6.0+cu124",
        polars_version="1.15.0",
        device_type="cuda",
        device_name="Tesla T4",
        cpu_count=2,
        ram_gb=12.67,
        cuda_available=True,
        cuda_version="12.4",
        gpu_memory_gb=15.0,
        amp_enabled=True,
    )
    gpu_md = format_hardware_markdown(gpu_hw)
    assert "| Active Device | CUDA |" in gpu_md
    assert "| Accelerator / CPU | Tesla T4 |" in gpu_md
    assert "| CUDA | Available (CUDA 12.4) |" in gpu_md
    assert "| GPU Memory | 15.00 GiB |" in gpu_md
    assert "| Mixed Precision AMP | Enabled (FP16) |" in gpu_md
