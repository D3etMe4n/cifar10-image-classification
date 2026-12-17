"""Typer + Rich CLI delegating strictly to cifar10_lab.workflows."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from cifar10_lab.config import ExperimentConfig, load_config
from cifar10_lab.constants import MODEL_DISPLAY_NAMES, MODEL_NAMES
from cifar10_lab.packager import package_submission
from cifar10_lab.workflows import (
    run_compare_and_export,
    run_eda,
    run_evaluate,
    run_prepare,
    run_train_all,
)
from vision_core.training.trainer import EpochRecord

DEFAULT_CONFIG_PATH = Path("configs/full.yaml")
DEFAULT_NOTEBOOK_PATH = Path("notebooks/CIFAR10_Assignment.ipynb")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_REPORT_PDF = Path("report/report.pdf")
DEFAULT_DIST_DIR = Path("dist")

app = typer.Typer(
    name="cifar10",
    help="CIFAR-10 Image Classification Lab CLI.",
    no_args_is_help=True,
)
console = Console()


def _parse_model_selection(model: str) -> list[str]:
    """Parse --model value ('all' or a canonical model name) into a validated list."""
    normalized = model.strip().lower()
    if normalized == "all":
        return list(MODEL_NAMES)
    if normalized in MODEL_NAMES:
        return [normalized]
    valid = ", ".join([*MODEL_NAMES, "all"])
    raise typer.BadParameter(f"Invalid --model {model!r}. Choose one of: {valid}.")


def _load_cli_config(
    config: Path,
    *,
    device: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    output_dir: Path | None = None,
    target_models: list[str] | None = None,
) -> ExperimentConfig:
    """Load YAML config with optional CLI overrides applied."""
    overrides: dict[str, Any] = {}
    if device is not None:
        overrides["device"] = device
    if epochs is not None:
        overrides["epochs"] = epochs
    if batch_size is not None:
        overrides["batch_size"] = batch_size
    if output_dir is not None:
        overrides["output_dir"] = output_dir

    return load_config(config, overrides=overrides, target_models=target_models)


@app.command()
def prepare(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML experiment config."),
    ] = DEFAULT_CONFIG_PATH,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Re-download Parquet and rebuild split manifest."),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override results output directory."),
    ] = None,
) -> None:
    """Download/cache uoft-cs/cifar10 Parquet files and build stratified splits."""
    cfg = _load_cli_config(config, output_dir=output_dir)
    info = run_prepare(cfg, force=force)
    split_counts = info["split_counts"]
    assert isinstance(split_counts, dict)

    table = Table(title="CIFAR-10 Dataset Prepared", show_header=True)
    table.add_column("Item", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Raw Train Parquet", str(info["raw_train_path"]))
    table.add_row("Raw Test Parquet", str(info["raw_test_path"]))
    table.add_row("Split Manifest", str(info["split_manifest_path"]))
    for split_name, count in split_counts.items():
        table.add_row(f"Split: {split_name}", f"{count:,} images")
    console.print(table)


@app.command()
def eda(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML experiment config."),
    ] = DEFAULT_CONFIG_PATH,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override results output directory."),
    ] = None,
) -> None:
    """Run Polars EDA summaries and generate sample grid & class distribution plots."""
    cfg = _load_cli_config(config, output_dir=output_dir)
    bundle = run_eda(cfg, output_dir=output_dir)

    splits_table = Table(title="Split Counts", show_header=True)
    splits_table.add_column("Split", style="cyan")
    splits_table.add_column("Total Images", justify="right", style="green")
    for row in bundle.summary.split_counts.to_dicts():
        splits_table.add_row(str(row["split"]), f"{int(row['total_images']):,}")
    console.print(splits_table)

    stats = bundle.summary.image_stats.to_dicts()[0]
    stats_table = Table(title="Sampled Image & Pixel Statistics", show_header=True)
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value", style="white")
    for key, val in stats.items():
        stats_table.add_row(str(key), str(val))
    console.print(stats_table)

    tf_table = Table(title="Transform & Augmentation Pipeline", show_header=True)
    tf_table.add_column("Transform", style="cyan")
    tf_table.add_column("Splits", style="magenta")
    tf_table.add_column("Purpose", style="white")
    for item in bundle.transform_explanations:
        tf_table.add_row(item["name"], item["splits"], item["purpose"])
    console.print(tf_table)

    console.print(f"[green]Saved sample grid:[/green] {bundle.sample_grid_path}")
    console.print(f"[green]Saved class distribution:[/green] {bundle.class_distribution_path}")
    console.print(f"[green]Saved split counts CSV:[/green] {bundle.split_counts_csv_path}")
    console.print(
        f"[green]Saved class distribution CSV:[/green] {bundle.class_distribution_csv_path}"
    )
    console.print(f"[green]Saved image stats JSON:[/green] {bundle.image_stats_json_path}")


@app.command()
def train(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model to train: custom_cnn | resnet18_scratch | resnet18_finetune | all.",
        ),
    ] = "all",
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML experiment config."),
    ] = DEFAULT_CONFIG_PATH,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Device override: auto | cpu | cuda | mps."),
    ] = None,
    epochs: Annotated[
        int | None,
        typer.Option("--epochs", help="Override total training epochs per selected model."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", help="Override DataLoader batch size."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override results output directory."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Retrain from scratch even if summary.json exists."),
    ] = False,
) -> None:
    """Train one or all configured CIFAR-10 models."""
    selected_models = _parse_model_selection(model)
    cfg = _load_cli_config(
        config,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        output_dir=output_dir,
        target_models=selected_models,
    )

    task_ids: dict[str, TaskID] = {}
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("{task.fields[metrics]}"),
        console=console,
    ) as progress:

        def _on_epoch(model_name: str, record: EpochRecord, total_epochs: int) -> None:
            if model_name not in task_ids:
                label = MODEL_DISPLAY_NAMES.get(model_name, model_name)
                task_ids[model_name] = progress.add_task(
                    label,
                    total=total_epochs,
                    metrics="",
                )
            metrics_str = (
                f"[{record.stage}] "
                f"tr_loss={record.train_loss:.4f} tr_acc={record.train_acc * 100:.2f}% "
                f"val_loss={record.val_loss:.4f} val_acc={record.val_acc * 100:.2f}%"
            )
            progress.update(
                task_ids[model_name],
                completed=record.epoch,
                metrics=metrics_str,
            )

        results = run_train_all(
            cfg,
            model_names=selected_models,
            force=force,
            progress_callback=_on_epoch,
        )

    summary_table = Table(title="Training Summary", show_header=True)
    summary_table.add_column("Model", style="cyan")
    summary_table.add_column("Best Epoch", justify="right")
    summary_table.add_column("Best Val Acc", justify="right", style="green")
    summary_table.add_column("Best Val Loss", justify="right")
    summary_table.add_column("Total Params", justify="right")
    summary_table.add_column("Trainable Params", justify="right")
    summary_table.add_column("Size (MB)", justify="right")
    summary_table.add_column("Time (min)", justify="right")

    for name, res in results.items():
        summary_table.add_row(
            MODEL_DISPLAY_NAMES.get(name, name),
            str(res.best_epoch),
            f"{res.best_val_acc * 100:.2f}%",
            f"{res.best_val_loss:.4f}",
            f"{res.total_params:,}",
            f"{res.trainable_params_full:,}",
            f"{res.model_size_mb:.2f}",
            f"{res.total_time_sec / 60.0:.2f}",
        )
    console.print(summary_table)


@app.command(name="eval")
def evaluate(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model to evaluate: custom_cnn | resnet18_scratch | resnet18_finetune | all.",
        ),
    ] = "all",
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML experiment config."),
    ] = DEFAULT_CONFIG_PATH,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Device override: auto | cpu | cuda | mps."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", help="Override DataLoader batch size."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override results output directory."),
    ] = None,
) -> None:
    """Reload best checkpoints and evaluate on the held-out Test set."""
    selected_models = _parse_model_selection(model)
    cfg = _load_cli_config(
        config,
        device=device,
        batch_size=batch_size,
        output_dir=output_dir,
        target_models=selected_models,
    )
    eval_results = run_evaluate(cfg, model_names=selected_models, output_dir=output_dir)

    table = Table(title="Test Set Evaluation", show_header=True)
    table.add_column("Model", style="cyan")
    table.add_column("Test Loss", justify="right")
    table.add_column("Test Acc", justify="right", style="green")
    table.add_column("Macro Precision", justify="right")
    table.add_column("Macro Recall", justify="right")
    table.add_column("Macro F1", justify="right", style="bold green")
    table.add_column("Weighted F1", justify="right")

    for name, res in eval_results.items():
        table.add_row(
            MODEL_DISPLAY_NAMES.get(name, name),
            f"{res.test_loss:.4f}",
            f"{res.test_accuracy * 100:.2f}%",
            f"{res.macro_precision * 100:.2f}%",
            f"{res.macro_recall * 100:.2f}%",
            f"{res.macro_f1 * 100:.2f}%",
            f"{res.weighted_f1 * 100:.2f}%",
        )
    console.print(table)


@app.command()
def compare(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML experiment config."),
    ] = DEFAULT_CONFIG_PATH,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Device override: auto | cpu | cuda | mps."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override results output directory."),
    ] = None,
) -> None:
    """Compare all models, export results/metrics.csv, plots, and error analysis."""
    cfg = _load_cli_config(config, device=device, output_dir=output_dir)
    bundle = run_compare_and_export(cfg, output_dir=output_dir)

    table = Table(title="Model Comparison (results/metrics.csv)", show_header=True)
    table.add_column("Model", style="cyan")
    table.add_column("Best Val Acc", justify="right")
    table.add_column("Test Acc", justify="right", style="green")
    table.add_column("Macro P", justify="right")
    table.add_column("Macro R", justify="right")
    table.add_column("Macro F1", justify="right", style="bold green")
    table.add_column("Total Params", justify="right")
    table.add_column("Time (min)", justify="right")
    table.add_column("Best Ep", justify="right")
    table.add_column("Size (MB)", justify="right")

    for row in bundle.metrics_df.to_dicts():
        table.add_row(
            str(row["display_name"]),
            f"{float(row['best_val_accuracy']) * 100:.2f}%",
            f"{float(row['test_accuracy']) * 100:.2f}%",
            f"{float(row['test_macro_precision']) * 100:.2f}%",
            f"{float(row['test_macro_recall']) * 100:.2f}%",
            f"{float(row['test_macro_f1']) * 100:.2f}%",
            f"{int(row['total_params']):,}",
            f"{float(row['training_time_min']):.3f}",
            str(int(row["best_epoch"])),
            f"{float(row['model_size_mb']):.2f}",
        )
    console.print(table)

    best_display = MODEL_DISPLAY_NAMES.get(bundle.best_model_name, bundle.best_model_name)
    console.print(f"[bold green]Best performing model:[/bold green] {best_display}")

    best_confused = bundle.top_confused_pairs[bundle.best_model_name]
    if not best_confused.is_empty():
        err_table = Table(
            title=f"Top Confused Pairs ({best_display})",
            show_header=True,
        )
        err_table.add_column("True Class", style="cyan")
        err_table.add_column("Predicted Class", style="red")
        err_table.add_column("Count", justify="right")
        err_table.add_column("Error Rate (%)", justify="right")
        for row in best_confused.to_dicts():
            err_table.add_row(
                str(row["true_class"]),
                str(row["pred_class"]),
                str(int(row["error_count"])),
                f"{float(row['error_rate_pct']):.2f}%",
            )
        console.print(err_table)

    console.print(f"[green]Exported metrics CSV:[/green] {bundle.metrics_csv_path}")
    console.print(f"[green]Exported learning curves:[/green] {bundle.learning_curves_path}")
    console.print(f"[green]Exported confusion matrices:[/green] {bundle.confusion_matrices_path}")
    console.print(f"[green]Exported misclassified grid:[/green] {bundle.misclassified_path}")


@app.command()
def pack(
    name: Annotated[
        str,
        typer.Option("--name", "-n", help="Student name (e.g., NguyenVanA) for ZIP filename."),
    ],
    notebook: Annotated[
        Path,
        typer.Option("--notebook", help="Path to executed CIFAR10_Assignment.ipynb."),
    ] = DEFAULT_NOTEBOOK_PATH,
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Directory containing metrics.csv and result plots."),
    ] = DEFAULT_RESULTS_DIR,
    report: Annotated[
        Path,
        typer.Option("--report", help="Path to exported 3-5 page report.pdf."),
    ] = DEFAULT_REPORT_PDF,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Destination directory for the ZIP archive."),
    ] = DEFAULT_DIST_DIR,
    allow_missing_report: Annotated[
        bool,
        typer.Option(
            "--allow-missing-report",
            help="Allow packaging without report.pdf (for dry runs before PDF export).",
        ),
    ] = False,
) -> None:
    """Validate required outputs and build CIFAR10_Assignment_<HoTen>.zip."""
    try:
        zip_path = package_submission(
            student_name=name,
            notebook_path=notebook,
            results_dir=results_dir,
            report_pdf=report,
            output_dir=output_dir,
            allow_missing_report=allow_missing_report,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Submission Archive Created", show_header=True)
    table.add_column("Archive Member", style="cyan")
    table.add_column("Original Size (KB)", justify="right", style="green")
    table.add_column("Compressed Size (KB)", justify="right")

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        for info in zf.infolist():
            table.add_row(
                info.filename,
                f"{info.file_size / 1024.0:.2f}",
                f"{info.compress_size / 1024.0:.2f}",
            )

    console.print(table)
    zip_kb = zip_path.stat().st_size / 1024.0
    console.print(f"[bold green]Packaged submission:[/bold green] {zip_path} ({zip_kb:.2f} KB)")


if __name__ == "__main__":
    app()
