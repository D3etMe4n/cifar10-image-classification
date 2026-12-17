"""Unit tests for vision_core.evaluation.metrics and vision_core.visualization.plots."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from tests.conftest import TEST_CLASS_NAMES, build_synthetic_df
from vision_core.data import PolarsImageDataset, compute_eda_summary, extract_image_bytes
from vision_core.evaluation import (
    evaluate_classifier,
    extract_misclassified,
    top_confused_pairs,
)
from vision_core.runtime import RuntimeContext
from vision_core.visualization import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_learning_curves,
    plot_misclassified_grid,
    plot_sample_grid,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class _ScriptedClassifier(nn.Module):
    """Deterministic classifier producing controlled logits from pixel RGB intensity."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.head = nn.Linear(3, num_classes)
        # Map RGB channels cleanly: R->0, G->1, B->2, constant bias for class 3.
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.weight[0, 0] = 5.0
            self.head.weight[1, 1] = 5.0
            self.head.weight[2, 2] = 5.0
            self.head.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 2.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3))
        return self.head(pooled)


def test_evaluate_classifier_and_error_analysis(cpu_runtime: RuntimeContext) -> None:
    """evaluate_classifier computes exact metrics, CM, per-class report, and error tables."""
    df = extract_image_bytes(build_synthetic_df(num_classes=4, samples_per_class=6))
    tf = transforms.ToTensor()
    ds = PolarsImageDataset(df, transform=tf)
    loader = DataLoader(ds, batch_size=7, shuffle=False)

    model = _ScriptedClassifier(num_classes=4)
    res = evaluate_classifier(
        model_name="scripted",
        model=model,
        test_loader=loader,
        class_names=TEST_CLASS_NAMES,
        runtime=cpu_runtime,
    )

    assert res.model_name == "scripted"
    assert res.predictions.height == 24
    assert res.per_class_report.height == 4
    assert res.confusion_matrix.shape == (4, 4)
    assert res.confusion_matrix.sum() == 24
    assert 0.0 <= res.test_accuracy <= 1.0
    assert math.isclose(
        res.test_accuracy,
        float(res.confusion_matrix.trace()) / 24.0,
        rel_tol=1e-9,
    )

    confused = top_confused_pairs(res.confusion_matrix, TEST_CLASS_NAMES, top_k=5)
    assert confused.columns == ["true_class", "pred_class", "error_count", "error_rate_pct"]
    assert confused.height > 0

    zero_err_cm = np.diag([5, 5, 5, 5]).astype(np.int64)
    empty_confused = top_confused_pairs(zero_err_cm, TEST_CLASS_NAMES)
    assert empty_confused.is_empty()

    errors = extract_misclassified(res.predictions, limit=4)
    assert errors.height <= 4
    assert all(not flag for flag in errors["is_correct"].to_list())


def test_all_plotting_functions_produce_valid_pngs(
    cpu_runtime: RuntimeContext,
    tmp_path: Path,
) -> None:
    """All 5 visualization helpers generate non-empty valid PNG files."""
    df = extract_image_bytes(build_synthetic_df(num_classes=4, samples_per_class=6))
    ds = PolarsImageDataset(df, transform=transforms.ToTensor())
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    model = _ScriptedClassifier(num_classes=4)
    eval_res = evaluate_classifier("scripted", model, loader, TEST_CLASS_NAMES, cpu_runtime)

    eda = compute_eda_summary({"train": df}, TEST_CLASS_NAMES, sample_pixel_limit=12, seed=42)

    history = pl.DataFrame(
        {
            "epoch": [1, 2, 3],
            "stage": ["s1", "s2", "s2"],
            "train_loss": [1.2, 0.8, 0.5],
            "train_acc": [0.4, 0.65, 0.8],
            "val_loss": [1.1, 0.85, 0.6],
            "val_acc": [0.45, 0.6, 0.75],
            "lr": [1e-3, 1e-4, 5e-5],
            "epoch_time_sec": [0.1, 0.1, 0.1],
        }
    )

    sample_png = plot_sample_grid(
        ds, TEST_CLASS_NAMES, tmp_path / "sample_grid.png", samples_per_class=2
    )
    dist_png = plot_class_distribution(eda.class_distribution, tmp_path / "class_dist.png")
    curves_png = plot_learning_curves({"scripted": history}, tmp_path / "curves.png")
    cm_png = plot_confusion_matrices({"scripted": eval_res}, TEST_CLASS_NAMES, tmp_path / "cm.png")
    err_df = extract_misclassified(eval_res.predictions, limit=20)
    err_png = plot_misclassified_grid(ds, err_df, TEST_CLASS_NAMES, tmp_path / "misclassified.png")
    zero_err_png = plot_misclassified_grid(
        ds,
        eval_res.predictions.head(0),
        TEST_CLASS_NAMES,
        tmp_path / "misclassified_empty.png",
    )

    for png_path in (sample_png, dist_png, curves_png, cm_png, err_png, zero_err_png):
        assert png_path.is_file()
        data = png_path.read_bytes()
        assert len(data) > 500
        assert data.startswith(PNG_MAGIC)
