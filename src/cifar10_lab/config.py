"""Pydantic v2 configuration schemas, YAML loading, and CLI override merging."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cifar10_lab.constants import MODEL_NAMES
from vision_core.training.trainer import StageConfig


class DataConfig(BaseModel):
    """Dataset, split, and DataLoader settings."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = "uoft-cs/cifar10"
    image_size: int = Field(default=96, ge=16)
    batch_size: int = Field(default=64, ge=1)
    val_size: int | float = 5000
    num_workers: int | None = Field(default=None, ge=0)
    max_train_samples: int | None = Field(default=None, ge=1)
    max_val_samples: int | None = Field(default=None, ge=1)
    max_test_samples: int | None = Field(default=None, ge=1)

    @field_validator("val_size")
    @classmethod
    def _validate_val_size(cls, value: int | float) -> int | float:
        if isinstance(value, bool):
            raise ValueError(
                "val_size cannot be a boolean; provide an int count or float fraction."
            )
        if isinstance(value, int):
            if value < 1:
                raise ValueError(f"Integer val_size must be >= 1, got {value}.")
            return value
        if not (0.0 < float(value) < 1.0):
            raise ValueError(f"Float val_size must be strictly in (0.0, 1.0), got {value}.")
        return float(value)


class StageSpec(BaseModel):
    """Single training stage configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str
    epochs: int = Field(ge=1)
    freeze_backbone: bool = False
    backbone_lr: float | None = Field(default=None, gt=0)
    head_lr: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    scheduler: Literal["cosine", "none"] = "cosine"
    momentum: float = Field(default=0.9, ge=0)

    def to_stage_config(self) -> StageConfig:
        """Convert to vision_core StageConfig, keeping backbone_lr aligned when omitted."""
        resolved_backbone_lr = self.backbone_lr if self.backbone_lr is not None else self.head_lr
        return StageConfig(
            name=self.name,
            epochs=self.epochs,
            freeze_backbone=self.freeze_backbone,
            backbone_lr=resolved_backbone_lr,
            head_lr=self.head_lr,
            weight_decay=self.weight_decay,
            optimizer_name=self.optimizer,
            scheduler_name=self.scheduler,
            momentum=self.momentum,
        )


class ModelSpec(BaseModel):
    """Architecture and multi-stage training specification for one model."""

    model_config = ConfigDict(extra="forbid")

    pretrained: bool = False
    num_classes: int = Field(default=10, ge=2)
    stages: list[StageSpec] = Field(min_length=1)


class PathsConfig(BaseModel):
    """Filesystem locations for cached datasets, splits, checkpoints, and outputs."""

    model_config = ConfigDict(extra="forbid")

    data_dir: Path = Path("data")
    raw_data_dir: Path = Path("data/raw")
    splits_dir: Path = Path("data/splits")
    artifacts_dir: Path = Path("artifacts")
    results_dir: Path = Path("results")


class ExperimentConfig(BaseModel):
    """Top-level configuration validated across data, paths, runtime, and models."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = "cifar10_default"
    seed: int = 42
    device: str = "auto"
    use_amp: bool | None = None
    deterministic: bool = False
    data: DataConfig = Field(default_factory=DataConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    models: dict[str, ModelSpec]

    @model_validator(mode="after")
    def _validate_models_compliance(self) -> ExperimentConfig:
        if not self.models:
            raise ValueError("models must contain at least one model configuration.")

        for model_name, spec in self.models.items():
            if model_name not in MODEL_NAMES:
                raise ValueError(
                    f"Unsupported model {model_name!r}; expected one of {MODEL_NAMES}."
                )
            if model_name == "custom_cnn" and spec.pretrained:
                raise ValueError("custom_cnn must train from scratch (pretrained=True is invalid).")
            if model_name == "resnet18_scratch" and spec.pretrained:
                raise ValueError(
                    "resnet18_scratch must train from scratch (pretrained=True is invalid)."
                )
            if model_name == "resnet18_finetune" and all(
                stage.freeze_backbone for stage in spec.stages
            ):
                raise ValueError(
                    "resnet18_finetune must unfreeze the backbone in at least one stage "
                    "(head-only training does not satisfy fine-tuning)."
                )

        return self


def _apply_epoch_override(
    models_dict: dict[str, Any],
    epochs: int,
    target_models: Sequence[str] | None,
) -> None:
    """Apply total epoch override cleanly across 1-stage and multi-stage models."""
    if epochs < 1:
        raise ValueError(f"epochs override must be >= 1, got {epochs}.")

    selected = list(target_models) if target_models is not None else list(models_dict.keys())
    for name in selected:
        if name not in models_dict:
            continue
        stages = models_dict[name].get("stages", [])
        if not stages:
            continue
        if len(stages) == 1:
            stages[0]["epochs"] = epochs
            continue

        if epochs < len(stages):
            raise ValueError(
                f"Model {name!r} has {len(stages)} stages; epochs override ({epochs}) "
                f"must be >= {len(stages)} so every stage runs at least 1 epoch."
            )

        if len(stages) == 2:
            orig_s1 = int(stages[0].get("epochs", 1))
            s1 = min(orig_s1, max(1, epochs // 5), epochs - 1)
            s2 = epochs - s1
            stages[0]["epochs"] = s1
            stages[1]["epochs"] = s2
        else:
            base, rem = divmod(epochs, len(stages))
            for idx, stage in enumerate(stages):
                stage["epochs"] = base + (1 if idx == len(stages) - 1 else 0)
            if rem > 1:
                stages[-1]["epochs"] += rem - 1


def load_config(
    path: Path | str,
    overrides: dict[str, Any] | None = None,
    target_models: Sequence[str] | None = None,
) -> ExperimentConfig:
    """Load a YAML ExperimentConfig and apply optional flat or nested overrides."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration file {config_path} must contain a YAML mapping.")

    raw: dict[str, Any] = dict(loaded)
    raw.setdefault("data", {})
    raw.setdefault("paths", {})
    raw.setdefault("models", {})

    if overrides:
        for key in ("experiment_name", "seed", "device", "use_amp", "deterministic"):
            if key in overrides and overrides[key] is not None:
                raw[key] = overrides[key]

        if isinstance(overrides.get("data"), dict):
            raw["data"] = {**raw["data"], **overrides["data"]}

        for key in (
            "repo_id",
            "image_size",
            "batch_size",
            "val_size",
            "num_workers",
            "max_train_samples",
            "max_val_samples",
            "max_test_samples",
        ):
            if key in overrides and overrides[key] is not None:
                raw["data"][key] = overrides[key]

        if isinstance(overrides.get("paths"), dict):
            raw["paths"] = {**raw["paths"], **overrides["paths"]}

        if overrides.get("data_dir") is not None:
            data_dir = Path(overrides["data_dir"])
            raw["paths"]["data_dir"] = data_dir
            if overrides.get("raw_data_dir") is None:
                raw["paths"]["raw_data_dir"] = data_dir / "raw"
            if overrides.get("splits_dir") is None:
                raw["paths"]["splits_dir"] = data_dir / "splits"

        for key in ("raw_data_dir", "splits_dir", "artifacts_dir", "results_dir"):
            if key in overrides and overrides[key] is not None:
                raw["paths"][key] = overrides[key]

        if overrides.get("output_dir") is not None:
            raw["paths"]["results_dir"] = overrides["output_dir"]

        if isinstance(overrides.get("models"), dict):
            for model_name, model_patch in overrides["models"].items():
                if model_name in raw["models"] and isinstance(model_patch, dict):
                    raw["models"][model_name] = {**raw["models"][model_name], **model_patch}
                else:
                    raw["models"][model_name] = model_patch

        if (
            overrides.get("pretrained") is not None
            and "resnet18_finetune" in raw["models"]
            and isinstance(raw["models"]["resnet18_finetune"], dict)
        ):
            raw["models"]["resnet18_finetune"]["pretrained"] = bool(overrides["pretrained"])

        if overrides.get("epochs") is not None:
            _apply_epoch_override(
                models_dict=raw["models"],
                epochs=int(overrides["epochs"]),
                target_models=target_models,
            )

    return ExperimentConfig.model_validate(raw)
