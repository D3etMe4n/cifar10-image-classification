"""Shared high-level experiment workflows used by both the CLI and Jupyter/Colab notebook."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from cifar10_lab.config import ExperimentConfig
from cifar10_lab.constants import (
    CIFAR10_CLASSES,
    METRICS_CSV_COLUMNS,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    TRANSFORM_EXPLANATIONS,
)
from cifar10_lab.data import (
    build_dataloaders,
    download_and_cache_cifar10_parquet,
    get_split_manifest_path,
    prepare_cifar10_splits,
)
from cifar10_lab.models.registry import build_model
from vision_core.data.eda import EDASummary, compute_eda_summary
from vision_core.data.parquet import PolarsImageDataset
from vision_core.evaluation.metrics import (
    EvaluationResult,
    evaluate_classifier,
    extract_misclassified,
    top_confused_pairs,
)
from vision_core.models.utils import load_weights_only, weights_file_size_mb
from vision_core.runtime import build_runtime_context
from vision_core.training.trainer import MultiStageTrainer, ProgressCallback, TrainResult
from vision_core.visualization.plots import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_learning_curves,
    plot_misclassified_grid,
    plot_sample_grid,
)


@dataclass(frozen=True)
class EDAReportBundle:
    """Complete EDA tables, generated figures, and transform documentation."""

    summary: EDASummary
    sample_grid_path: Path
    class_distribution_path: Path
    split_counts_csv_path: Path
    class_distribution_csv_path: Path
    image_stats_json_path: Path
    transform_explanations: list[dict[str, str]]


@dataclass(frozen=True)
class CompareBundle:
    """Aggregated cross-model comparison metrics, plots, and error analysis outputs."""

    metrics_df: pl.DataFrame
    metrics_csv_path: Path
    learning_curves_path: Path
    confusion_matrices_path: Path
    misclassified_path: Path
    best_model_name: str
    eval_results: dict[str, EvaluationResult]
    histories: dict[str, pl.DataFrame]
    top_confused_pairs: dict[str, pl.DataFrame]
    top_confused_csv_paths: dict[str, Path]
    misclassified_best_df: pl.DataFrame


def _resolve_model_names(
    cfg: ExperimentConfig,
    model_names: Sequence[str] | None,
) -> list[str]:
    """Resolve and validate requested model names in canonical assignment order."""
    if model_names is None:
        resolved = [name for name in MODEL_NAMES if name in cfg.models]
    else:
        resolved = list(model_names)

    for name in resolved:
        if name not in cfg.models:
            raise ValueError(
                f"Model {name!r} is not configured in ExperimentConfig (available: "
                f"{list(cfg.models.keys())})."
            )
    if not resolved:
        raise ValueError("No models selected for execution.")
    return resolved


def run_prepare(
    cfg: ExperimentConfig,
    force: bool = False,
) -> dict[str, Path | dict[str, int]]:
    """Download/cache CIFAR-10 Parquet files and create or load the stratified split."""
    raw_train_path, raw_test_path = download_and_cache_cifar10_parquet(
        raw_dir=cfg.paths.raw_data_dir,
        repo_id=cfg.data.repo_id,
        force=force,
    )
    splits = prepare_cifar10_splits(cfg, force=force)
    return {
        "raw_train_path": raw_train_path,
        "raw_test_path": raw_test_path,
        "split_manifest_path": get_split_manifest_path(cfg),
        "split_counts": {name: df.height for name, df in splits.items()},
    }


def run_eda(
    cfg: ExperimentConfig,
    output_dir: Path | None = None,
    sample_pixel_limit: int = 1000,
    samples_per_class: int = 2,
) -> EDAReportBundle:
    """Compute Polars EDA summaries and export sample grid & class distribution plots."""
    out_dir = Path(output_dir) if output_dir is not None else cfg.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = prepare_cifar10_splits(cfg, force=False)
    summary = compute_eda_summary(
        splits=splits,
        class_names=CIFAR10_CLASSES,
        sample_pixel_limit=sample_pixel_limit,
        seed=cfg.seed,
    )

    train_raw_ds = PolarsImageDataset(splits["train"], transform=None)
    sample_grid_path = plot_sample_grid(
        dataset=train_raw_ds,
        class_names=CIFAR10_CLASSES,
        output_path=out_dir / "eda_sample_grid.png",
        samples_per_class=samples_per_class,
        seed=cfg.seed,
    )
    class_distribution_path = plot_class_distribution(
        class_dist_df=summary.class_distribution,
        output_path=out_dir / "eda_class_distribution.png",
    )

    split_counts_csv_path = out_dir / "eda_split_counts.csv"
    class_distribution_csv_path = out_dir / "eda_class_distribution.csv"
    image_stats_json_path = out_dir / "eda_image_stats.json"

    summary.split_counts.write_csv(split_counts_csv_path)
    summary.class_distribution.write_csv(class_distribution_csv_path)
    image_stats_json_path.write_text(
        json.dumps(summary.image_stats.to_dicts(), indent=2),
        encoding="utf-8",
    )

    return EDAReportBundle(
        summary=summary,
        sample_grid_path=sample_grid_path,
        class_distribution_path=class_distribution_path,
        split_counts_csv_path=split_counts_csv_path,
        class_distribution_csv_path=class_distribution_csv_path,
        image_stats_json_path=image_stats_json_path,
        transform_explanations=list(TRANSFORM_EXPLANATIONS),
    )


def run_train(
    cfg: ExperimentConfig,
    model_name: str,
    force: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> TrainResult:
    """Train a single configured CIFAR-10 model and persist checkpoints and history."""
    if model_name not in cfg.models:
        raise ValueError(
            f"Model {model_name!r} is not configured in ExperimentConfig "
            f"(available: {list(cfg.models.keys())})."
        )

    spec = cfg.models[model_name]
    runtime = build_runtime_context(
        device_pref=cfg.device,
        seed=cfg.seed,
        use_amp=cfg.use_amp,
        deterministic=cfg.deterministic,
    )
    splits = prepare_cifar10_splits(cfg, force=False)
    loaders = build_dataloaders(splits=splits, cfg=cfg, runtime=runtime)

    model, param_group_fn = build_model(
        model_name=model_name,
        pretrained=spec.pretrained,
        num_classes=spec.num_classes,
    )
    stages = [stage.to_stage_config() for stage in spec.stages]

    trainer = MultiStageTrainer(
        runtime=runtime,
        checkpoint_dir=cfg.paths.artifacts_dir,
        progress_callback=progress_callback,
    )
    return trainer.fit(
        model_name=model_name,
        model=model,
        stages=stages,
        train_loader=loaders.train_loader,
        val_loader=loaders.val_loader,
        param_group_fn=param_group_fn,
        force=force,
    )


def run_train_all(
    cfg: ExperimentConfig,
    model_names: Sequence[str] | None = None,
    force: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, TrainResult]:
    """Train all selected CIFAR-10 models sequentially using identical splits and seeds."""
    selected = _resolve_model_names(cfg, model_names)
    results: dict[str, TrainResult] = {}
    for model_name in selected:
        results[model_name] = run_train(
            cfg=cfg,
            model_name=model_name,
            force=force,
            progress_callback=progress_callback,
        )
    return results


def run_evaluate(
    cfg: ExperimentConfig,
    model_names: Sequence[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, EvaluationResult]:
    """Reload each model's best_weights.pt, evaluate on Test, and export per-class CSVs."""
    selected = _resolve_model_names(cfg, model_names)
    out_dir = Path(output_dir) if output_dir is not None else cfg.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime = build_runtime_context(
        device_pref=cfg.device,
        seed=cfg.seed,
        use_amp=cfg.use_amp,
        deterministic=cfg.deterministic,
    )
    splits = prepare_cifar10_splits(cfg, force=False)
    loaders = build_dataloaders(splits=splits, cfg=cfg, runtime=runtime)

    eval_results: dict[str, EvaluationResult] = {}
    for model_name in selected:
        best_weights_path = cfg.paths.artifacts_dir / model_name / "best_weights.pt"
        if not best_weights_path.is_file():
            raise FileNotFoundError(
                f"Best weights checkpoint not found for {model_name!r}: {best_weights_path}. "
                "Run training before evaluation."
            )

        spec = cfg.models[model_name]
        # Avoid downloading pretrained backbone weights right before loading best_weights.pt.
        model, _ = build_model(
            model_name=model_name,
            pretrained=False,
            num_classes=spec.num_classes,
        )
        load_weights_only(model, best_weights_path, runtime.device)

        result = evaluate_classifier(
            model_name=model_name,
            model=model,
            test_loader=loaders.test_loader,
            class_names=CIFAR10_CLASSES,
            runtime=runtime,
        )
        result.per_class_report.write_csv(out_dir / f"per_class_report_{model_name}.csv")
        eval_results[model_name] = result

    return eval_results


def _load_training_artifacts(
    artifacts_dir: Path,
    model_name: str,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Load persisted summary.json, history.parquet, and best_weights metadata from disk."""
    model_dir = artifacts_dir / model_name
    summary_path = model_dir / "summary.json"
    history_path = model_dir / "history.parquet"
    best_weights_path = model_dir / "best_weights.pt"

    for required in (summary_path, history_path, best_weights_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"Missing training artifact {required} for {model_name!r}. "
                "Run training before compare."
            )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    history_df = pl.read_parquet(history_path)
    summary["model_size_mb"] = weights_file_size_mb(best_weights_path)
    return summary, history_df


def run_compare_and_export(
    cfg: ExperimentConfig,
    model_names: Sequence[str] | None = None,
    eval_results: dict[str, EvaluationResult] | None = None,
    output_dir: Path | None = None,
    misclassified_limit: int = 20,
) -> CompareBundle:
    """Aggregate metrics, plot comparison & error figures, and export results/metrics.csv."""
    selected = _resolve_model_names(cfg, model_names)
    out_dir = Path(output_dir) if output_dir is not None else cfg.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_evals: dict[str, EvaluationResult] = (
        dict(eval_results) if eval_results is not None else {}
    )
    missing_evals = [name for name in selected if name not in resolved_evals]
    if missing_evals:
        resolved_evals.update(run_evaluate(cfg=cfg, model_names=missing_evals, output_dir=out_dir))

    histories_by_name: dict[str, pl.DataFrame] = {}
    histories_for_plot: dict[str, pl.DataFrame] = {}
    evals_for_plot: dict[str, EvaluationResult] = {}
    confused_tables: dict[str, pl.DataFrame] = {}
    confused_paths: dict[str, Path] = {}
    metrics_rows: list[dict[str, Any]] = []

    for model_name in selected:
        summary, history_df = _load_training_artifacts(cfg.paths.artifacts_dir, model_name)
        ev = resolved_evals[model_name]
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        histories_by_name[model_name] = history_df
        histories_for_plot[display_name] = history_df
        evals_for_plot[display_name] = ev

        confused_df = top_confused_pairs(ev.confusion_matrix, CIFAR10_CLASSES, top_k=8)
        confused_csv_path = out_dir / f"top_confused_pairs_{model_name}.csv"
        confused_df.write_csv(confused_csv_path)
        confused_tables[model_name] = confused_df
        confused_paths[model_name] = confused_csv_path

        metrics_rows.append(
            {
                "model_name": model_name,
                "display_name": display_name,
                "best_val_accuracy": round(float(summary["best_val_acc"]), 6),
                "test_accuracy": round(float(ev.test_accuracy), 6),
                "test_macro_precision": round(float(ev.macro_precision), 6),
                "test_macro_recall": round(float(ev.macro_recall), 6),
                "test_macro_f1": round(float(ev.macro_f1), 6),
                "total_params": int(summary["total_params"]),
                "trainable_params": int(summary["trainable_params_full"]),
                "training_time_min": round(float(summary["total_time_sec"]) / 60.0, 4),
                "best_epoch": int(summary["best_epoch"]),
                "model_size_mb": round(float(summary["model_size_mb"]), 4),
            }
        )

    metrics_schema: dict[str, pl.DataType] = {
        "model_name": pl.String,
        "display_name": pl.String,
        "best_val_accuracy": pl.Float64,
        "test_accuracy": pl.Float64,
        "test_macro_precision": pl.Float64,
        "test_macro_recall": pl.Float64,
        "test_macro_f1": pl.Float64,
        "total_params": pl.Int64,
        "trainable_params": pl.Int64,
        "training_time_min": pl.Float64,
        "best_epoch": pl.Int64,
        "model_size_mb": pl.Float64,
    }
    metrics_df = pl.DataFrame(metrics_rows, schema=metrics_schema).select(list(METRICS_CSV_COLUMNS))
    metrics_csv_path = out_dir / "metrics.csv"
    metrics_df.write_csv(metrics_csv_path)

    learning_curves_path = plot_learning_curves(
        histories=histories_for_plot,
        output_path=out_dir / "learning_curves.png",
    )
    confusion_matrices_path = plot_confusion_matrices(
        eval_results=evals_for_plot,
        class_names=CIFAR10_CLASSES,
        output_path=out_dir / "confusion_matrices.png",
    )

    best_model_name = max(
        selected,
        key=lambda name: (resolved_evals[name].test_accuracy, resolved_evals[name].macro_f1),
    )
    misclassified_best_df = extract_misclassified(
        resolved_evals[best_model_name].predictions,
        limit=max(20, misclassified_limit),
    )

    splits = prepare_cifar10_splits(cfg, force=False)
    raw_test_ds = PolarsImageDataset(splits["test"], transform=None)
    misclassified_path = plot_misclassified_grid(
        dataset=raw_test_ds,
        misclassified_df=misclassified_best_df,
        class_names=CIFAR10_CLASSES,
        output_path=out_dir / "misclassified_best_model.png",
        max_items=max(20, misclassified_limit),
    )

    return CompareBundle(
        metrics_df=metrics_df,
        metrics_csv_path=metrics_csv_path,
        learning_curves_path=learning_curves_path,
        confusion_matrices_path=confusion_matrices_path,
        misclassified_path=misclassified_path,
        best_model_name=best_model_name,
        eval_results={name: resolved_evals[name] for name in selected},
        histories=histories_by_name,
        top_confused_pairs=confused_tables,
        top_confused_csv_paths=confused_paths,
        misclassified_best_df=misclassified_best_df,
    )
