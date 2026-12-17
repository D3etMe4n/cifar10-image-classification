"""Matplotlib and Seaborn visualization helpers safe for both CLI and Jupyter/Colab."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl

from vision_core.data.parquet import PolarsImageDataset
from vision_core.evaluation.metrics import EvaluationResult


def _ensure_headless_backend() -> None:
    """Switch Matplotlib to Agg when running outside an IPython/Jupyter kernel."""
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg", force=False)


def _get_plotting_libs() -> tuple[Any, Any]:
    """Ensure safe backend selection before importing pyplot and seaborn."""
    _ensure_headless_backend()
    import matplotlib.pyplot as plt
    import seaborn as sns

    return plt, sns


def plot_sample_grid(
    dataset: PolarsImageDataset,
    class_names: Sequence[str],
    output_path: Path | str,
    samples_per_class: int = 2,
    seed: int = 42,
) -> Path:
    """Render and save a grid showing sample images for every class."""
    plt, _ = _get_plotting_libs()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(dataset.labels)

    fig, axes = plt.subplots(
        samples_per_class,
        num_classes,
        figsize=(max(10.0, num_classes * 1.4), max(3.2, samples_per_class * 1.7)),
        constrained_layout=True,
    )
    axes_2d = np.atleast_2d(axes)

    try:
        for class_idx, class_name in enumerate(class_names):
            matching = np.flatnonzero(labels_arr == class_idx)
            chosen: list[int] = []
            if len(matching) > 0:
                replace = len(matching) < samples_per_class
                chosen = rng.choice(matching, size=samples_per_class, replace=replace).tolist()

            for row_idx in range(samples_per_class):
                ax = axes_2d[row_idx, class_idx]
                ax.axis("off")
                if row_idx < len(chosen):
                    img = dataset.get_raw_image(int(chosen[row_idx]))
                    ax.imshow(img)
                if row_idx == 0:
                    ax.set_title(f"{class_idx}: {class_name}", fontsize=9, fontweight="bold")

        fig.suptitle("Sample Images per Class", fontsize=12, fontweight="bold")
        fig.savefig(target, dpi=160)
    finally:
        plt.close(fig)

    return target


def plot_class_distribution(
    class_dist_df: pl.DataFrame,
    output_path: Path | str,
) -> Path:
    """Plot per-class sample counts grouped by dataset split."""
    plt, sns = _get_plotting_libs()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    plot_df = class_dist_df.with_columns(
        (pl.col("label").cast(pl.String) + ": " + pl.col("class_name")).alias("class_label")
    ).sort(["label", "split"])

    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    try:
        sns.barplot(
            data=plot_df.to_dict(as_series=False),
            x="class_label",
            y="count",
            hue="split",
            ax=ax,
        )
        ax.set_title("Class Distribution Across Splits", fontsize=12, fontweight="bold")
        ax.set_xlabel("Class")
        ax.set_ylabel("Image Count")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.3)
        fig.savefig(target, dpi=160)
    finally:
        plt.close(fig)

    return target


def plot_learning_curves(
    histories: dict[str, pl.DataFrame],
    output_path: Path | str,
    title: str | None = None,
) -> Path:
    """Plot Train vs Validation Loss and Accuracy curves for one or more models."""
    if not histories:
        raise ValueError("histories must contain at least one model entry.")

    plt, _ = _get_plotting_libs()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    n_models = len(histories)
    fig, axes = plt.subplots(
        n_models,
        2,
        figsize=(12, max(3.6, 3.5 * n_models)),
        constrained_layout=True,
        squeeze=False,
    )

    try:
        for row_idx, (model_name, hist_df) in enumerate(histories.items()):
            ordered = hist_df.sort("epoch")
            epochs = ordered["epoch"].to_list()
            train_loss = ordered["train_loss"].to_list()
            val_loss = ordered["val_loss"].to_list()
            train_acc = [acc * 100.0 for acc in ordered["train_acc"].to_list()]
            val_acc = [acc * 100.0 for acc in ordered["val_acc"].to_list()]
            stages = ordered["stage"].to_list() if "stage" in ordered.columns else []

            transition_epochs: list[float] = []
            for idx in range(1, len(stages)):
                if stages[idx] != stages[idx - 1]:
                    transition_epochs.append((epochs[idx - 1] + epochs[idx]) / 2.0)

            ax_loss = axes[row_idx, 0]
            ax_acc = axes[row_idx, 1]

            ax_loss.plot(epochs, train_loss, marker="o", markersize=3, label="Train Loss")
            ax_loss.plot(epochs, val_loss, marker="s", markersize=3, label="Val Loss")
            ax_loss.set_title(f"{model_name} — Loss", fontsize=11, fontweight="bold")
            ax_loss.set_xlabel("Epoch")
            ax_loss.set_ylabel("Cross-Entropy Loss")
            ax_loss.grid(alpha=0.3)

            ax_acc.plot(epochs, train_acc, marker="o", markersize=3, label="Train Acc")
            ax_acc.plot(epochs, val_acc, marker="s", markersize=3, label="Val Acc")
            ax_acc.set_title(f"{model_name} — Accuracy", fontsize=11, fontweight="bold")
            ax_acc.set_xlabel("Epoch")
            ax_acc.set_ylabel("Accuracy (%)")
            ax_acc.grid(alpha=0.3)

            for trans_x in transition_epochs:
                ax_loss.axvline(trans_x, linestyle="--", color="gray", alpha=0.7, label="Unfreeze")
                ax_acc.axvline(trans_x, linestyle="--", color="gray", alpha=0.7, label="Unfreeze")

            ax_loss.legend(loc="best", fontsize=8)
            ax_acc.legend(loc="best", fontsize=8)

        fig.suptitle(
            title or "Training & Validation Learning Curves", fontsize=13, fontweight="bold"
        )
        fig.savefig(target, dpi=160)
    finally:
        plt.close(fig)

    return target


def plot_confusion_matrices(
    eval_results: dict[str, EvaluationResult],
    class_names: Sequence[str],
    output_path: Path | str,
) -> Path:
    """Plot side-by-side confusion matrix heatmaps with explicit 0..C-1 class ticks."""
    if not eval_results:
        raise ValueError("eval_results must contain at least one model entry.")

    plt, sns = _get_plotting_libs()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tick_labels = [f"{idx}: {name}" for idx, name in enumerate(class_names)]
    n_models = len(eval_results)
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(max(6.2, 5.8 * n_models), 5.4),
        constrained_layout=True,
        squeeze=False,
    )

    try:
        for col_idx, (model_name, res) in enumerate(eval_results.items()):
            ax = axes[0, col_idx]
            sns.heatmap(
                res.confusion_matrix,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=col_idx == n_models - 1,
                xticklabels=tick_labels,
                yticklabels=tick_labels if col_idx == 0 else False,
                ax=ax,
                annot_kws={"size": 7},
            )
            ax.set_title(
                f"{model_name}\n(Acc: {res.test_accuracy * 100:.2f}%, "
                f"Macro F1: {res.macro_f1 * 100:.2f}%)",
                fontsize=10,
                fontweight="bold",
            )
            ax.set_xlabel("Predicted Label")
            if col_idx == 0:
                ax.set_ylabel("True Label")
            ax.tick_params(axis="x", rotation=45, labelsize=8)
            ax.tick_params(axis="y", rotation=0, labelsize=8)

        fig.suptitle("Test Set Confusion Matrices", fontsize=13, fontweight="bold")
        fig.savefig(target, dpi=180)
    finally:
        plt.close(fig)

    return target


def plot_misclassified_grid(
    dataset: PolarsImageDataset,
    misclassified_df: pl.DataFrame,
    class_names: Sequence[str],
    output_path: Path | str,
    max_items: int = 20,
) -> Path:
    """Plot a grid of misclassified test images annotated with True/Predicted labels."""
    plt, _ = _get_plotting_libs()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    subset = misclassified_df.head(max_items)
    n_items = subset.height

    if n_items == 0:
        fig, ax = plt.subplots(figsize=(6, 2.5), constrained_layout=True)
        try:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "No misclassified test samples found.",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
            )
            fig.savefig(target, dpi=160)
        finally:
            plt.close(fig)
        return target

    cols = min(5, n_items)
    rows = math.ceil(n_items / cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * 2.5, rows * 2.7),
        constrained_layout=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    try:
        rows_data = subset.to_dicts()
        for ax_idx, ax in enumerate(axes_flat):
            ax.axis("off")
            if ax_idx >= n_items:
                continue
            item = rows_data[ax_idx]
            sample_idx = int(item["sample_idx"])
            true_lbl = int(item["true_label"])
            pred_lbl = int(item["pred_label"])
            conf = float(item["confidence"])

            img = dataset.get_raw_image(sample_idx)
            ax.imshow(img)
            ax.set_title(
                f"True: {class_names[true_lbl]}\nPred: {class_names[pred_lbl]} (p={conf:.2f})",
                fontsize=8,
                color="crimson",
            )

        fig.suptitle(f"Misclassified Test Samples (n={n_items})", fontsize=12, fontweight="bold")
        fig.savefig(target, dpi=160)
    finally:
        plt.close(fig)

    return target
