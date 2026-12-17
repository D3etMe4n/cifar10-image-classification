"""Offline integration tests for cifar10_lab config, workflows, and Typer CLI."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from cifar10_lab.cli import app
from cifar10_lab.config import load_config
from cifar10_lab.constants import CIFAR10_CLASSES, METRICS_CSV_COLUMNS, MODEL_NAMES
from cifar10_lab.data import prepare_cifar10_splits
from cifar10_lab.workflows import (
    run_compare_and_export,
    run_eda,
    run_evaluate,
    run_prepare,
    run_train_all,
)
from tests.conftest import build_synthetic_df
from vision_core.data.parquet import PolarsImageDataset

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_offline_cifar10_workspace(tmp_path: Path) -> Path:
    """Create a synthetic 10-class Parquet dataset and offline ExperimentConfig YAML."""
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    splits_dir = data_dir / "splits"
    artifacts_dir = tmp_path / "artifacts"
    results_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_df = build_synthetic_df(
        num_classes=10,
        samples_per_class=10,
        size=(32, 32),
        struct_format=True,
    )
    test_df = build_synthetic_df(
        num_classes=10,
        samples_per_class=5,
        size=(32, 32),
        struct_format=True,
    )
    train_df.write_parquet(raw_dir / "train.parquet")
    test_df.write_parquet(raw_dir / "test.parquet")

    config_payload = {
        "experiment_name": "offline_integration",
        "seed": 42,
        "device": "cpu",
        "use_amp": False,
        "deterministic": False,
        "data": {
            "repo_id": "uoft-cs/cifar10",
            "image_size": 32,
            "batch_size": 16,
            "val_size": 20,
            "num_workers": 0,
            "max_train_samples": None,
            "max_val_samples": None,
            "max_test_samples": None,
        },
        "paths": {
            "data_dir": str(data_dir),
            "raw_data_dir": str(raw_dir),
            "splits_dir": str(splits_dir),
            "artifacts_dir": str(artifacts_dir),
            "results_dir": str(results_dir),
        },
        "models": {
            "custom_cnn": {
                "pretrained": False,
                "num_classes": 10,
                "stages": [
                    {
                        "name": "scratch",
                        "epochs": 1,
                        "freeze_backbone": False,
                        "head_lr": 1e-3,
                        "weight_decay": 1e-4,
                        "optimizer": "adamw",
                        "scheduler": "cosine",
                    }
                ],
            },
            "resnet18_scratch": {
                "pretrained": False,
                "num_classes": 10,
                "stages": [
                    {
                        "name": "scratch",
                        "epochs": 1,
                        "freeze_backbone": False,
                        "backbone_lr": 1e-3,
                        "head_lr": 1e-3,
                        "weight_decay": 1e-4,
                        "optimizer": "adamw",
                        "scheduler": "cosine",
                    }
                ],
            },
            "resnet18_finetune": {
                "pretrained": False,
                "num_classes": 10,
                "stages": [
                    {
                        "name": "freeze_head_warmup",
                        "epochs": 1,
                        "freeze_backbone": True,
                        "head_lr": 1e-3,
                        "weight_decay": 1e-4,
                        "optimizer": "adamw",
                        "scheduler": "cosine",
                    },
                    {
                        "name": "full_finetune",
                        "epochs": 1,
                        "freeze_backbone": False,
                        "backbone_lr": 1e-4,
                        "head_lr": 3e-4,
                        "weight_decay": 1e-4,
                        "optimizer": "adamw",
                        "scheduler": "cosine",
                    },
                ],
            },
        },
    }

    cfg_path = tmp_path / "offline_config.yaml"
    cfg_path.write_text(yaml.safe_dump(config_payload, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_repo_configs_and_overrides(tmp_path: Path) -> None:
    full_cfg = load_config(REPO_ROOT / "configs" / "full.yaml")
    smoke_cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")

    assert full_cfg.data.image_size == 96
    assert full_cfg.data.batch_size == 64
    assert full_cfg.data.val_size == 5000
    assert smoke_cfg.data.image_size == 64
    assert smoke_cfg.data.max_train_samples == 400
    assert smoke_cfg.data.max_val_samples == 100
    assert smoke_cfg.data.max_test_samples == 200

    # Verify resnet18_scratch keeps backbone_lr aligned with head_lr=1e-3.
    scratch_stage = full_cfg.models["resnet18_scratch"].stages[0].to_stage_config()
    assert scratch_stage.backbone_lr == pytest.approx(1e-3)
    assert scratch_stage.head_lr == pytest.approx(1e-3)

    overridden = load_config(
        REPO_ROOT / "configs" / "full.yaml",
        overrides={
            "device": "cpu",
            "batch_size": 16,
            "epochs": 6,
            "output_dir": tmp_path / "custom_out",
            "pretrained": False,
        },
    )
    assert overridden.device == "cpu"
    assert overridden.data.batch_size == 16
    assert overridden.paths.results_dir == tmp_path / "custom_out"
    assert overridden.models["custom_cnn"].stages[0].epochs == 6
    assert overridden.models["resnet18_finetune"].pretrained is False
    assert sum(s.epochs for s in overridden.models["resnet18_finetune"].stages) == 6

    # Reject head-only resnet18_finetune and pretrained=True on custom_cnn.
    bad_yaml = tmp_path / "bad.yaml"
    raw = yaml.safe_load((REPO_ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    raw["models"]["resnet18_finetune"]["stages"] = [
        {"name": "head_only", "epochs": 2, "freeze_backbone": True, "head_lr": 1e-3}
    ]
    bad_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="unfreeze"):
        load_config(bad_yaml)

    raw_custom = yaml.safe_load((REPO_ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    raw_custom["models"]["custom_cnn"]["pretrained"] = True
    bad_yaml.write_text(yaml.safe_dump(raw_custom), encoding="utf-8")
    with pytest.raises(ValidationError, match="custom_cnn"):
        load_config(bad_yaml)


def test_workflows_end_to_end_offline(tmp_path: Path) -> None:
    cfg_path = _write_offline_cifar10_workspace(tmp_path)
    cfg = load_config(cfg_path)

    prep_info = run_prepare(cfg)
    assert prep_info["split_counts"] == {"train": 80, "val": 20, "test": 50}
    assert Path(prep_info["split_manifest_path"]).is_file()

    eda_bundle = run_eda(cfg, sample_pixel_limit=50)
    assert eda_bundle.sample_grid_path.is_file()
    assert eda_bundle.sample_grid_path.stat().st_size > 0
    assert eda_bundle.class_distribution_path.is_file()
    assert eda_bundle.class_distribution_path.stat().st_size > 0
    assert eda_bundle.split_counts_csv_path.is_file()
    assert eda_bundle.class_distribution_csv_path.is_file()
    assert eda_bundle.image_stats_json_path.is_file()
    assert len(eda_bundle.transform_explanations) == 6

    train_results = run_train_all(cfg)
    assert list(train_results.keys()) == list(MODEL_NAMES)
    assert train_results["resnet18_finetune"].history["stage"].to_list() == [
        "freeze_head_warmup",
        "full_finetune",
    ]
    assert train_results["resnet18_finetune"].trainable_params_full == 11_181_642

    eval_results = run_evaluate(cfg)
    assert list(eval_results.keys()) == list(MODEL_NAMES)
    for model_name, ev in eval_results.items():
        assert ev.per_class_report.height == len(CIFAR10_CLASSES)
        assert (cfg.paths.results_dir / f"per_class_report_{model_name}.csv").is_file()

    # Verify compare works from disk artifacts alone without passing eval_results.
    compare_bundle = run_compare_and_export(cfg, misclassified_limit=20)
    assert compare_bundle.metrics_csv_path.is_file()
    assert compare_bundle.learning_curves_path.is_file()
    assert compare_bundle.learning_curves_path.stat().st_size > 0
    assert compare_bundle.confusion_matrices_path.is_file()
    assert compare_bundle.confusion_matrices_path.stat().st_size > 0
    assert compare_bundle.misclassified_path.is_file()
    assert compare_bundle.misclassified_path.stat().st_size > 0

    metrics_df = pl.read_csv(compare_bundle.metrics_csv_path)
    assert tuple(metrics_df.columns) == METRICS_CSV_COLUMNS
    assert metrics_df["model_name"].to_list() == list(MODEL_NAMES)

    # Verify misclassified sample_idx aligns with raw test dataset labels.
    splits = prepare_cifar10_splits(cfg)
    raw_test_ds = PolarsImageDataset(splits["test"], transform=None)
    for row in compare_bundle.misclassified_best_df.to_dicts():
        assert raw_test_ds.labels[int(row["sample_idx"])] == int(row["true_label"])
    for model_name in MODEL_NAMES:
        assert (cfg.paths.results_dir / f"top_confused_pairs_{model_name}.csv").is_file()


def test_cli_end_to_end_offline(tmp_path: Path) -> None:
    cfg_path = _write_offline_cifar10_workspace(tmp_path)
    cli_out = tmp_path / "cli_results"
    runner = CliRunner()

    commands = [
        ["prepare", "--config", str(cfg_path), "--output-dir", str(cli_out)],
        ["eda", "--config", str(cfg_path), "--output-dir", str(cli_out)],
        ["train", "--model", "all", "--config", str(cfg_path), "--output-dir", str(cli_out)],
        ["eval", "--model", "all", "--config", str(cfg_path), "--output-dir", str(cli_out)],
        ["compare", "--config", str(cfg_path), "--output-dir", str(cli_out)],
    ]
    for args in commands:
        result = runner.invoke(app, args)
        assert result.exit_code == 0, f"CLI command {args} failed:\n{result.output}"

    for expected in (
        "eda_sample_grid.png",
        "eda_class_distribution.png",
        "metrics.csv",
        "learning_curves.png",
        "confusion_matrices.png",
        "misclassified_best_model.png",
    ):
        target = cli_out / expected
        assert target.is_file() and target.stat().st_size > 0

    bad = runner.invoke(app, ["train", "--model", "invalid_model", "--config", str(cfg_path)])
    assert bad.exit_code != 0
