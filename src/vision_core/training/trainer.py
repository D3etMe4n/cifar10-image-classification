"""Multi-stage PyTorch trainer with exact sample-weighted metrics and resume support."""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import polars as pl
import torch
import torch.nn as nn
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DataLoader

from vision_core.models.utils import (
    count_parameters,
    load_weights_only,
    save_weights_only,
    set_requires_grad,
    weights_file_size_mb,
)
from vision_core.runtime import RuntimeContext

ParamGroupFn = Callable[[nn.Module], tuple[list[nn.Parameter], list[nn.Parameter]]]
ProgressCallback = Callable[[str, "EpochRecord", int], None]

_HISTORY_SCHEMA: dict[str, pl.DataType] = {
    "epoch": pl.Int64,
    "stage": pl.String,
    "train_loss": pl.Float64,
    "train_acc": pl.Float64,
    "val_loss": pl.Float64,
    "val_acc": pl.Float64,
    "lr": pl.Float64,
    "epoch_time_sec": pl.Float64,
}


@dataclass(frozen=True)
class StageConfig:
    """Configuration for a single training stage (e.g., warmup or full fine-tune)."""

    name: str
    epochs: int
    freeze_backbone: bool = False
    backbone_lr: float = 1e-4
    head_lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer_name: Literal["adamw", "adam", "sgd"] = "adamw"
    scheduler_name: Literal["cosine", "none"] = "cosine"
    momentum: float = 0.9

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"Stage {self.name!r} epochs must be >= 1, got {self.epochs}.")
        if self.backbone_lr <= 0 or self.head_lr <= 0:
            raise ValueError("Learning rates must be strictly positive.")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")


@dataclass(frozen=True)
class EpochRecord:
    """Metrics and timing recorded at the end of a single epoch."""

    epoch: int
    stage: str
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    epoch_time_sec: float


@dataclass(frozen=True)
class TrainResult:
    """Complete summary returned after training (or reloading a completed run)."""

    model_name: str
    best_epoch: int
    best_val_acc: float
    best_val_loss: float
    total_time_sec: float
    history: pl.DataFrame
    best_weights_path: Path
    history_path: Path
    model_size_mb: float
    total_params: int
    trainable_params_full: int


def is_better_checkpoint(
    val_acc: float,
    val_loss: float,
    best_acc: float,
    best_loss: float,
) -> bool:
    """Select checkpoint with higher val_acc; break ties using strictly lower val_loss."""
    if val_acc > best_acc + 1e-12:
        return True
    return abs(val_acc - best_acc) <= 1e-12 and val_loss < best_loss


def _autocast_context(runtime: RuntimeContext) -> contextlib.AbstractContextManager[Any]:
    """Return CUDA autocast context when AMP is active, or nullcontext otherwise."""
    if runtime.use_amp and runtime.device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=runtime.amp_dtype, enabled=True)
    return contextlib.nullcontext()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: Optimizer,
    runtime: RuntimeContext,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    """Run one training epoch and return exact sample-weighted (loss, accuracy)."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    non_blocking = runtime.device.type == "cuda"

    for inputs, targets in loader:
        inputs = inputs.to(runtime.device, non_blocking=non_blocking)
        targets = targets.to(runtime.device, non_blocking=non_blocking)
        batch_size = int(targets.size(0))

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(runtime):
            logits = model(inputs)
            loss = criterion(logits, targets)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * batch_size
        preds = logits.detach().argmax(dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("train_loader yielded 0 samples.")

    return total_loss / total_samples, total_correct / total_samples


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    runtime: RuntimeContext,
) -> tuple[float, float]:
    """Run evaluation under model.eval() + inference_mode() with sample-weighted metrics."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    non_blocking = runtime.device.type == "cuda"

    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(runtime.device, non_blocking=non_blocking)
            targets = targets.to(runtime.device, non_blocking=non_blocking)
            batch_size = int(targets.size(0))

            with _autocast_context(runtime):
                logits = model(inputs)
                loss = criterion(logits, targets)

            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("val_loader yielded 0 samples.")

    return total_loss / total_samples, total_correct / total_samples


def _build_optimizer(
    param_groups: list[dict[str, Any]],
    stage: StageConfig,
) -> Optimizer:
    """Instantiate optimizer configured for a training stage."""
    name = stage.optimizer_name.lower()
    if name == "adamw":
        return AdamW(param_groups, weight_decay=stage.weight_decay)
    if name == "adam":
        return Adam(param_groups, weight_decay=stage.weight_decay)
    if name == "sgd":
        return SGD(param_groups, momentum=stage.momentum, weight_decay=stage.weight_decay)
    raise ValueError(f"Unsupported optimizer_name: {stage.optimizer_name!r}")


def _build_scheduler(
    optimizer: Optimizer,
    stage: StageConfig,
) -> LRScheduler | None:
    """Instantiate optional LR scheduler configured for a training stage."""
    name = stage.scheduler_name.lower()
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=stage.epochs)
    if name == "none":
        return None
    raise ValueError(f"Unsupported scheduler_name: {stage.scheduler_name!r}")


def _records_to_polars(records: Sequence[EpochRecord]) -> pl.DataFrame:
    """Convert epoch records into a strongly typed Polars DataFrame."""
    if not records:
        return pl.DataFrame(schema=_HISTORY_SCHEMA)
    return pl.DataFrame([asdict(rec) for rec in records], schema=_HISTORY_SCHEMA)


class MultiStageTrainer:
    """Orchestrates single- or multi-stage training with checkpointing and resume."""

    def __init__(
        self,
        runtime: RuntimeContext,
        checkpoint_dir: Path | str,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.runtime = runtime
        self.checkpoint_dir = Path(checkpoint_dir)
        self.progress_callback = progress_callback

    def fit(
        self,
        model_name: str,
        model: nn.Module,
        stages: Sequence[StageConfig],
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        param_group_fn: ParamGroupFn | None = None,
        force: bool = False,
        criterion: nn.Module | None = None,
    ) -> TrainResult:
        """Train across stages, persist weights-only best checkpoint and Polars history."""
        if not stages:
            raise ValueError("stages must contain at least one StageConfig.")

        model_dir = self.checkpoint_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        best_weights_path = model_dir / "best_weights.pt"
        resume_state_path = model_dir / "resume_state.pt"
        history_parquet_path = model_dir / "history.parquet"
        history_csv_path = model_dir / "history.csv"
        summary_json_path = model_dir / "summary.json"

        if (
            not force
            and summary_json_path.is_file()
            and best_weights_path.is_file()
            and history_parquet_path.is_file()
        ):
            summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
            history_df = pl.read_parquet(history_parquet_path)
            load_weights_only(model, best_weights_path, self.runtime.device)
            return TrainResult(
                model_name=model_name,
                best_epoch=int(summary["best_epoch"]),
                best_val_acc=float(summary["best_val_acc"]),
                best_val_loss=float(summary["best_val_loss"]),
                total_time_sec=float(summary["total_time_sec"]),
                history=history_df,
                best_weights_path=best_weights_path,
                history_path=history_parquet_path,
                model_size_mb=float(summary["model_size_mb"]),
                total_params=int(summary["total_params"]),
                trainable_params_full=int(summary["trainable_params_full"]),
            )

        if force:
            for stale_path in (summary_json_path, resume_state_path):
                if stale_path.exists():
                    stale_path.unlink()

        model.to(self.runtime.device)
        loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
        total_epochs_all = sum(stage.epochs for stage in stages)
        total_params = count_parameters(model).total_params

        records: list[EpochRecord] = []
        best_epoch = 0
        best_val_acc = -1.0
        best_val_loss = float("inf")
        elapsed_time_sec = 0.0
        trainable_params_full = 0
        global_epoch = 0
        resume_stage_idx = 0
        resume_stage_epoch = 0
        resume_payload: dict[str, Any] | None = None

        if not force and resume_state_path.is_file():
            resume_payload = torch.load(
                resume_state_path,
                map_location=self.runtime.device,
                weights_only=False,
            )
            model.load_state_dict(resume_payload["model_state_dict"])
            records = [EpochRecord(**item) for item in resume_payload["records"]]
            best_epoch = int(resume_payload["best_epoch"])
            best_val_acc = float(resume_payload["best_val_acc"])
            best_val_loss = float(resume_payload["best_val_loss"])
            elapsed_time_sec = float(resume_payload["elapsed_time_sec"])
            trainable_params_full = int(resume_payload["trainable_params_full"])
            global_epoch = int(resume_payload["global_epoch"])
            resume_stage_idx = int(resume_payload["stage_idx"])
            resume_stage_epoch = int(resume_payload["stage_epoch"])

        use_amp = bool(self.runtime.use_amp and self.runtime.device.type == "cuda")

        for stage_idx, stage in enumerate(stages):
            if resume_payload is not None:
                if stage_idx < resume_stage_idx:
                    continue
                if stage_idx == resume_stage_idx and resume_stage_epoch >= stage.epochs:
                    continue

            param_groups = self._configure_stage_params(model, stage, param_group_fn)
            trainable_params_full = max(
                trainable_params_full,
                count_parameters(model).trainable_params,
            )

            optimizer = _build_optimizer(param_groups, stage)
            scheduler = _build_scheduler(optimizer, stage)
            scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

            start_stage_epoch = 0
            if (
                resume_payload is not None
                and stage_idx == resume_stage_idx
                and 0 < resume_stage_epoch < stage.epochs
            ):
                optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
                if scheduler is not None and resume_payload.get("scheduler_state_dict") is not None:
                    scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
                if scaler is not None and resume_payload.get("scaler_state_dict") is not None:
                    scaler.load_state_dict(resume_payload["scaler_state_dict"])
                start_stage_epoch = resume_stage_epoch
                resume_payload = None

            for stage_ep in range(start_stage_epoch, stage.epochs):
                global_epoch += 1
                ep_start = time.perf_counter()
                current_lr = float(optimizer.param_groups[-1]["lr"])

                train_loss, train_acc = train_one_epoch(
                    model=model,
                    loader=train_loader,
                    criterion=loss_fn,
                    optimizer=optimizer,
                    runtime=self.runtime,
                    scaler=scaler,
                )
                val_loss, val_acc = evaluate_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=loss_fn,
                    runtime=self.runtime,
                )
                if scheduler is not None:
                    scheduler.step()

                epoch_time = time.perf_counter() - ep_start
                elapsed_time_sec += epoch_time

                if is_better_checkpoint(val_acc, val_loss, best_val_acc, best_val_loss):
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    best_epoch = global_epoch
                    save_weights_only(model, best_weights_path)

                record = EpochRecord(
                    epoch=global_epoch,
                    stage=stage.name,
                    train_loss=float(train_loss),
                    train_acc=float(train_acc),
                    val_loss=float(val_loss),
                    val_acc=float(val_acc),
                    lr=current_lr,
                    epoch_time_sec=float(epoch_time),
                )
                records.append(record)

                history_df = _records_to_polars(records)
                history_df.write_parquet(history_parquet_path)
                history_df.write_csv(history_csv_path)

                torch.save(
                    {
                        "model_state_dict": {
                            k: v.detach().cpu() for k, v in model.state_dict().items()
                        },
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": (
                            scheduler.state_dict() if scheduler is not None else None
                        ),
                        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                        "records": [asdict(item) for item in records],
                        "best_epoch": best_epoch,
                        "best_val_acc": best_val_acc,
                        "best_val_loss": best_val_loss,
                        "elapsed_time_sec": elapsed_time_sec,
                        "trainable_params_full": trainable_params_full,
                        "global_epoch": global_epoch,
                        "stage_idx": stage_idx,
                        "stage_epoch": stage_ep + 1,
                    },
                    resume_state_path,
                )

                if self.progress_callback is not None:
                    self.progress_callback(model_name, record, total_epochs_all)

            resume_payload = None

        history_df = _records_to_polars(records)
        history_df.write_parquet(history_parquet_path)
        history_df.write_csv(history_csv_path)

        model_size_mb = weights_file_size_mb(best_weights_path)
        summary_data = {
            "model_name": model_name,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "total_time_sec": elapsed_time_sec,
            "model_size_mb": model_size_mb,
            "total_params": total_params,
            "trainable_params_full": trainable_params_full,
            "hardware": self.runtime.hardware.to_dict(),
        }
        summary_json_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

        return TrainResult(
            model_name=model_name,
            best_epoch=best_epoch,
            best_val_acc=best_val_acc,
            best_val_loss=best_val_loss,
            total_time_sec=elapsed_time_sec,
            history=history_df,
            best_weights_path=best_weights_path,
            history_path=history_parquet_path,
            model_size_mb=model_size_mb,
            total_params=total_params,
            trainable_params_full=trainable_params_full,
        )

    @staticmethod
    def _configure_stage_params(
        model: nn.Module,
        stage: StageConfig,
        param_group_fn: ParamGroupFn | None,
    ) -> list[dict[str, Any]]:
        """Apply freeze/unfreeze policy and return optimizer parameter groups."""
        if stage.freeze_backbone:
            if param_group_fn is None:
                raise ValueError(
                    f"Stage {stage.name!r} sets freeze_backbone=True, "
                    "but no param_group_fn was provided."
                )
            backbone_params, head_params = param_group_fn(model)
            for param in backbone_params:
                param.requires_grad = False
            for param in head_params:
                param.requires_grad = True
            return [{"params": head_params, "lr": stage.head_lr}]

        set_requires_grad(model, True)
        if param_group_fn is not None:
            backbone_params, head_params = param_group_fn(model)
            return [
                {"params": backbone_params, "lr": stage.backbone_lr},
                {"params": head_params, "lr": stage.head_lr},
            ]

        return [{"params": list(model.parameters()), "lr": stage.head_lr}]
