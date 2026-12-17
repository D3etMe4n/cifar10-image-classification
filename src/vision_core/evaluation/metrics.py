"""Full test-set evaluation metrics, per-class reports, and error extraction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from vision_core.runtime import RuntimeContext


@dataclass(frozen=True)
class EvaluationResult:
    """Complete evaluation outputs computed over the full test dataset."""

    model_name: str
    test_loss: float
    test_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    confusion_matrix: np.ndarray
    per_class_report: pl.DataFrame
    predictions: pl.DataFrame


def evaluate_classifier(
    model_name: str,
    model: nn.Module,
    test_loader: DataLoader[Any],
    class_names: Sequence[str],
    runtime: RuntimeContext,
    criterion: nn.Module | None = None,
) -> EvaluationResult:
    """Evaluate a classifier on the full test loader using exact sample-weighted metrics."""
    if not class_names:
        raise ValueError("class_names must be non-empty.")

    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
    model.to(runtime.device)
    model.eval()
    non_blocking = runtime.device.type == "cuda"

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_confs: list[np.ndarray] = []

    with torch.inference_mode():
        for inputs, targets in test_loader:
            inputs = inputs.to(runtime.device, non_blocking=non_blocking)
            targets = targets.to(runtime.device, non_blocking=non_blocking)
            batch_size = int(targets.size(0))

            logits = model(inputs)
            loss = loss_fn(logits, targets)

            probs = torch.softmax(logits.float(), dim=1)
            confs, preds = probs.max(dim=1)

            total_loss += float(loss.item()) * batch_size
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_confs.append(confs.cpu().numpy())

    if total_samples == 0:
        raise ValueError("test_loader yielded 0 samples.")

    y_true = np.concatenate(all_targets).astype(np.int64)
    y_pred = np.concatenate(all_preds).astype(np.int64)
    y_conf = np.concatenate(all_confs).astype(np.float64)

    labels = list(range(len(class_names)))
    per_prec, per_rec, per_f1, per_sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(np.int64)

    per_class_report = pl.DataFrame(
        {
            "class_id": labels,
            "class_name": list(class_names),
            "precision": [float(x) for x in per_prec],
            "recall": [float(x) for x in per_rec],
            "f1_score": [float(x) for x in per_f1],
            "support": [int(x) for x in per_sup],
        },
        schema={
            "class_id": pl.Int64,
            "class_name": pl.String,
            "precision": pl.Float64,
            "recall": pl.Float64,
            "f1_score": pl.Float64,
            "support": pl.Int64,
        },
    )

    predictions = pl.DataFrame(
        {
            "sample_idx": list(range(total_samples)),
            "true_label": y_true.tolist(),
            "pred_label": y_pred.tolist(),
            "confidence": y_conf.tolist(),
            "is_correct": (y_true == y_pred).tolist(),
        },
        schema={
            "sample_idx": pl.Int64,
            "true_label": pl.Int64,
            "pred_label": pl.Int64,
            "confidence": pl.Float64,
            "is_correct": pl.Boolean,
        },
    )

    return EvaluationResult(
        model_name=model_name,
        test_loss=total_loss / total_samples,
        test_accuracy=total_correct / total_samples,
        macro_precision=float(macro_prec),
        macro_recall=float(macro_rec),
        macro_f1=float(macro_f1),
        weighted_f1=float(weighted_f1),
        confusion_matrix=cm,
        per_class_report=per_class_report,
        predictions=predictions,
    )


def top_confused_pairs(
    cm: np.ndarray,
    class_names: Sequence[str],
    top_k: int = 8,
) -> pl.DataFrame:
    """Extract top off-diagonal (true, predicted) error pairs from a confusion matrix."""
    num_classes = len(class_names)
    if cm.shape != (num_classes, num_classes):
        raise ValueError(f"Confusion matrix shape {cm.shape} does not match {num_classes} classes.")

    rows: list[dict[str, Any]] = []
    for true_idx in range(num_classes):
        row_total = int(cm[true_idx].sum())
        for pred_idx in range(num_classes):
            if true_idx == pred_idx:
                continue
            count = int(cm[true_idx, pred_idx])
            if count <= 0:
                continue
            error_rate_pct = (count / row_total * 100.0) if row_total > 0 else 0.0
            rows.append(
                {
                    "true_class": class_names[true_idx],
                    "pred_class": class_names[pred_idx],
                    "error_count": count,
                    "error_rate_pct": round(float(error_rate_pct), 2),
                }
            )

    schema = {
        "true_class": pl.String,
        "pred_class": pl.String,
        "error_count": pl.Int64,
        "error_rate_pct": pl.Float64,
    }
    if not rows:
        return pl.DataFrame(schema=schema)

    return (
        pl.DataFrame(rows, schema=schema)
        .sort(["error_count", "error_rate_pct"], descending=True)
        .head(top_k)
    )


def extract_misclassified(predictions: pl.DataFrame, limit: int = 24) -> pl.DataFrame:
    """Select misclassified samples prioritizing class diversity and high confidence."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}.")

    errors = predictions.filter(~pl.col("is_correct"))
    if errors.is_empty() or errors.height <= limit:
        return errors.sort("confidence", descending=True)

    # Round-robin across true_label groups ordered by highest confidence for diversity.
    sorted_errors = errors.sort(
        ["true_label", "confidence", "sample_idx"], descending=[False, True, False]
    )
    buckets: dict[int, list[dict[str, Any]]] = {}
    for row in sorted_errors.to_dicts():
        buckets.setdefault(int(row["true_label"]), []).append(row)

    selected: list[dict[str, Any]] = []
    class_keys = sorted(buckets.keys())
    depth = 0
    while len(selected) < limit:
        added_this_round = False
        for key in class_keys:
            bucket = buckets[key]
            if depth < len(bucket):
                selected.append(bucket[depth])
                added_this_round = True
                if len(selected) >= limit:
                    break
        if not added_this_round:
            break
        depth += 1

    return pl.DataFrame(selected, schema=predictions.schema).sort("confidence", descending=True)
