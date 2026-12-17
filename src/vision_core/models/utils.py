"""Model inspection, parameter management, and weights-only serialization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ParamSummary:
    """Breakdown of total, trainable, and frozen model parameters."""

    total_params: int
    trainable_params: int
    frozen_params: int


@dataclass(frozen=True)
class LayerShapeRow:
    """Output shape and parameter count recorded for a traced module."""

    layer_name: str
    layer_type: str
    output_shape: tuple[int, ...]
    params: int


def count_parameters(model: nn.Module) -> ParamSummary:
    """Count total, trainable, and frozen parameters in a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ParamSummary(
        total_params=total,
        trainable_params=trainable,
        frozen_params=total - trainable,
    )


def save_weights_only(model: nn.Module, path: Path | str) -> Path:
    """Persist strictly model.state_dict() tensors (no optimizer or scheduler state)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(weights, target)
    return target


def load_weights_only(
    model: nn.Module,
    path: Path | str,
    device: torch.device | str,
) -> nn.Module:
    """Load a weights-only state_dict checkpoint onto the target device."""
    target = Path(path)
    resolved_device = torch.device(device)
    state_dict = torch.load(target, map_location=resolved_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(resolved_device)
    return model


def weights_file_size_mb(path: Path | str) -> float:
    """Return file size in MiB (bytes / 1024**2)."""
    target = Path(path)
    return target.stat().st_size / (1024 * 1024)


def set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    """Enable or disable gradient computation for all parameters in a module."""
    for param in module.parameters():
        param.requires_grad = requires_grad


def _extract_output_shape(output: Any) -> tuple[int, ...]:
    """Extract tensor shape from a module forward output (Tensor or nested container)."""
    if isinstance(output, torch.Tensor):
        return tuple(output.shape)
    if isinstance(output, tuple | list):
        for item in output:
            if isinstance(item, torch.Tensor):
                return tuple(item.shape)
    return ()


def trace_layer_shapes(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 3, 96, 96),
    max_depth: int = 2,
) -> list[LayerShapeRow]:
    """Trace output shapes and parameter counts using temporary forward hooks."""
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}.")

    rows: list[LayerShapeRow] = []
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    try:
        first_param = next(model.parameters())
        model_device = first_param.device
    except StopIteration:
        model_device = torch.device("cpu")

    was_training = model.training

    def _register_hook(name: str, module: nn.Module) -> None:
        param_count = sum(p.numel() for p in module.parameters())

        def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            rows.append(
                LayerShapeRow(
                    layer_name=name,
                    layer_type=module.__class__.__name__,
                    output_shape=_extract_output_shape(output),
                    params=param_count,
                )
            )

        hooks.append(module.register_forward_hook(_hook))

    try:
        for name, module in model.named_modules():
            if not name:
                continue
            depth = name.count(".") + 1
            is_leaf = len(list(module.children())) == 0
            if (is_leaf and depth <= max_depth) or depth == max_depth:
                _register_hook(name, module)

        model.eval()
        dummy = torch.zeros(input_shape, device=model_device)
        with torch.inference_mode():
            model(dummy)
    finally:
        for handle in hooks:
            handle.remove()
        model.train(was_training)

    return rows
