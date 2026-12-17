"""Unit tests for vision_core.models.utils."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from vision_core.models.utils import (
    count_parameters,
    load_weights_only,
    save_weights_only,
    set_requires_grad,
    trace_layer_shapes,
    weights_file_size_mb,
)


class _TinyConvNet(nn.Module):
    """Minimal 2-block CNN for testing model inspection utilities."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def test_count_parameters_and_set_requires_grad() -> None:
    """count_parameters accurately tracks frozen and trainable parameters."""
    model = _TinyConvNet(num_classes=4)
    summary_all = count_parameters(model)
    assert summary_all.total_params == summary_all.trainable_params
    assert summary_all.frozen_params == 0

    set_requires_grad(model.features, False)
    summary_frozen = count_parameters(model)
    feat_params = sum(p.numel() for p in model.features.parameters())
    cls_params = sum(p.numel() for p in model.classifier.parameters())
    assert summary_frozen.frozen_params == feat_params
    assert summary_frozen.trainable_params == cls_params
    assert summary_frozen.total_params == feat_params + cls_params


def test_save_and_load_weights_only(tmp_path: Path) -> None:
    """save_weights_only stores strictly state_dict tensors and reloads identically."""
    src_model = _TinyConvNet(num_classes=4)
    ckpt_path = save_weights_only(src_model, tmp_path / "weights" / "best_weights.pt")
    assert ckpt_path.is_file()

    loaded_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert isinstance(loaded_obj, dict)
    assert set(loaded_obj.keys()) == set(src_model.state_dict().keys())
    assert all(isinstance(val, torch.Tensor) for val in loaded_obj.values())

    size_mb = weights_file_size_mb(ckpt_path)
    assert size_mb == ckpt_path.stat().st_size / (1024 * 1024)
    assert size_mb > 0.0

    dst_model = _TinyConvNet(num_classes=4)
    load_weights_only(dst_model, ckpt_path, torch.device("cpu"))
    for k in src_model.state_dict():
        assert torch.equal(src_model.state_dict()[k], dst_model.state_dict()[k])


def test_trace_layer_shapes_cleans_hooks_and_preserves_mode() -> None:
    """trace_layer_shapes returns shapes/params, cleans hooks, and restores training flag."""
    model = _TinyConvNet(num_classes=4)
    model.train()

    rows = trace_layer_shapes(model, input_shape=(2, 3, 16, 16), max_depth=2)
    assert len(rows) > 0
    assert rows[-1].output_shape == (2, 4)
    assert model.training is True

    # Verify zero leftover forward hooks on any submodule.
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0
