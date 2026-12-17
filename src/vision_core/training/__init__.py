"""Multi-stage PyTorch training loop and checkpoint management."""

from vision_core.training.trainer import (
    EpochRecord,
    MultiStageTrainer,
    ParamGroupFn,
    ProgressCallback,
    StageConfig,
    TrainResult,
    evaluate_epoch,
    is_better_checkpoint,
    train_one_epoch,
)

__all__ = [
    "EpochRecord",
    "MultiStageTrainer",
    "ParamGroupFn",
    "ProgressCallback",
    "StageConfig",
    "TrainResult",
    "evaluate_epoch",
    "is_better_checkpoint",
    "train_one_epoch",
]
