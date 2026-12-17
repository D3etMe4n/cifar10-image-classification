"""Unit tests for vision_core.runtime and package boundary invariants."""

from __future__ import annotations

import ast
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from vision_core.runtime import (
    build_runtime_context,
    get_dataloader_kwargs,
    get_hardware_info,
    resolve_device,
    seed_everything,
)


def test_seed_everything_reproducible() -> None:
    """Seeding produces identical random, NumPy, and PyTorch sequences."""
    seed_everything(123, deterministic=False)
    py_a = [random.random() for _ in range(3)]
    np_a = np.random.rand(3)
    th_a = torch.rand(3)

    seed_everything(123, deterministic=True)
    py_b = [random.random() for _ in range(3)]
    np_b = np.random.rand(3)
    th_b = torch.rand(3)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(th_a, th_b)
    assert torch.are_deterministic_algorithms_enabled()

    # Reset deterministic flag to default after test.
    seed_everything(42, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()


def test_resolve_device_auto_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_device handles auto fallback, unavailable devices, and invalid inputs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("vision_core.runtime._mps_is_available", lambda: False)

    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")

    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda:0")
    with pytest.raises(RuntimeError, match="MPS"):
        resolve_device("mps")
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_device("tpu")


def test_build_runtime_context_disables_amp_on_cpu() -> None:
    """AMP must always stay disabled on CPU even when use_amp=True is passed."""
    ctx = build_runtime_context(device_pref="cpu", seed=42, use_amp=True)
    assert ctx.device == torch.device("cpu")
    assert ctx.use_amp is False
    assert ctx.amp_dtype == torch.float32
    assert ctx.hardware.amp_enabled is False
    assert ctx.hardware.device_type == "cpu"
    assert ctx.hardware.cpu_count >= 1
    assert ctx.hardware.to_dict()["device_type"] == "cpu"


def test_get_hardware_info_and_dataloader_kwargs() -> None:
    """HardwareInfo and DataLoader kwargs match device characteristics."""
    hw = get_hardware_info(torch.device("cpu"), use_amp=True)
    assert hw.amp_enabled is False
    assert hw.device_type == "cpu"

    cpu_kwargs = get_dataloader_kwargs(torch.device("cpu"))
    assert cpu_kwargs["pin_memory"] is False
    assert cpu_kwargs["num_workers"] >= 0

    cpu_zero = get_dataloader_kwargs(torch.device("cpu"), num_workers=0)
    assert cpu_zero == {"num_workers": 0, "pin_memory": False, "persistent_workers": False}

    cuda_kwargs = get_dataloader_kwargs(torch.device("cuda"), num_workers=2)
    assert cuda_kwargs == {"num_workers": 2, "pin_memory": True, "persistent_workers": True}

    with pytest.raises(ValueError, match="num_workers"):
        get_dataloader_kwargs(torch.device("cpu"), num_workers=-1)


def test_vision_core_has_zero_cifar10_lab_imports() -> None:
    """Enforce strict architectural boundary: vision_core never imports cifar10_lab."""
    vision_core_root = Path(__file__).resolve().parents[1] / "src" / "vision_core"
    py_files = sorted(vision_core_root.rglob("*.py"))
    assert py_files

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("cifar10_lab"), (
                        f"Forbidden import {alias.name!r} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("cifar10_lab"), (
                    f"Forbidden import from {node.module!r} in {path}"
                )
