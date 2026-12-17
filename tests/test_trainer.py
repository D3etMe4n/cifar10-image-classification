"""Unit tests for vision_core.training.trainer."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from vision_core.runtime import RuntimeContext
from vision_core.training import (
    MultiStageTrainer,
    StageConfig,
    evaluate_epoch,
    is_better_checkpoint,
    train_one_epoch,
)


class _TwoStageToyNet(nn.Module):
    """Toy backbone + head network to verify freeze/unfreeze and exact gradients."""

    def __init__(self, in_features: int = 8, num_classes: int = 4) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ReLU(),
        )
        self.head = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _split_toy_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    assert isinstance(model, _TwoStageToyNet)
    return list(model.backbone.parameters()), list(model.head.parameters())


def test_is_better_checkpoint_tie_breaker() -> None:
    """Higher val_acc wins; equal val_acc breaks ties via strictly lower val_loss."""
    assert is_better_checkpoint(0.80, 0.90, 0.79, 0.50) is True
    assert is_better_checkpoint(0.78, 0.10, 0.79, 0.50) is False
    assert is_better_checkpoint(0.80, 0.40, 0.80, 0.50) is True
    assert is_better_checkpoint(0.80, 0.60, 0.80, 0.50) is False
    assert is_better_checkpoint(0.80, 0.50, 0.80, 0.50) is False


def test_exact_sample_weighted_metrics_uneven_batches(cpu_runtime: RuntimeContext) -> None:
    """Epoch loss and accuracy are weighted by sample count across uneven batches (7 + 3)."""
    torch.manual_seed(0)
    x = torch.randn(10, 4)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

    # Zero-weight linear layer yields identical logits=0 for every sample -> identical loss.
    model = nn.Linear(4, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([1.0, 0.0]))  # always predicts class 0

    loader = DataLoader(TensorDataset(x, y), batch_size=7, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    # Hand-compute per-batch losses and sample-weighted vs naive batch-mean metrics.
    with torch.inference_mode():
        logits_all = model(x)
        expected_loss = float(criterion(logits_all, y).item())
        expected_acc = 0.5  # 5 of 10 samples have label 0

        # Batch 1 (7 items: four 0s, three 1s -> acc 4/7), Batch 2 (3 items: one 0, two 1s -> 1/3)
        naive_mean_acc = ((4 / 7) + (1 / 3)) / 2.0

    eval_loss, eval_acc = evaluate_epoch(model, loader, criterion, cpu_runtime)
    assert math.isclose(eval_loss, expected_loss, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(eval_acc, expected_acc, rel_tol=1e-6, abs_tol=1e-6)
    assert not math.isclose(eval_acc, naive_mean_acc, abs_tol=1e-3)

    # Also verify train_one_epoch runs without AMP/GradScaler warnings on CPU.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train_loss, train_acc = train_one_epoch(
            model, loader, criterion, optimizer, cpu_runtime, scaler=None
        )
    assert len(caught) == 0
    assert math.isclose(train_loss, expected_loss, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(train_acc, expected_acc, rel_tol=1e-6, abs_tol=1e-6)


def test_multistage_trainer_freeze_unfreeze_and_skip_force(
    cpu_runtime: RuntimeContext,
    tmp_path: Path,
) -> None:
    """Stage 1 keeps backbone bitwise frozen; Stage 2 updates backbone; skip/force work."""
    torch.manual_seed(7)
    train_x = torch.randn(24, 8)
    train_y = torch.arange(24) % 4
    val_x = torch.randn(12, 8)
    val_y = torch.arange(12) % 4

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=8, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=6, shuffle=False)

    model = _TwoStageToyNet(in_features=8, num_classes=4)
    init_backbone = [p.detach().clone() for p in model.backbone.parameters()]
    init_head = [p.detach().clone() for p in model.head.parameters()]

    stage1 = StageConfig(
        name="warmup_frozen",
        epochs=2,
        freeze_backbone=True,
        head_lr=5e-2,
        weight_decay=1e-2,
    )
    stage2 = StageConfig(
        name="full_finetune",
        epochs=2,
        freeze_backbone=False,
        backbone_lr=2e-2,
        head_lr=5e-2,
        weight_decay=1e-4,
    )

    trainer = MultiStageTrainer(runtime=cpu_runtime, checkpoint_dir=tmp_path / "ckpt")

    # Run Stage 1 alone first to inspect bitwise frozen backbone parameters.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_s1 = trainer.fit(
            model_name="toy",
            model=model,
            stages=[stage1],
            train_loader=train_loader,
            val_loader=val_loader,
            param_group_fn=_split_toy_params,
        )
    assert len(caught) == 0
    assert res_s1.history["epoch"].to_list() == [1, 2]
    for p_before, p_after in zip(init_backbone, model.backbone.parameters(), strict=True):
        assert torch.equal(p_before, p_after)
    assert any(
        not torch.equal(p_before, p_after)
        for p_before, p_after in zip(init_head, model.head.parameters(), strict=True)
    )

    # Now force-run full 2-stage schedule (4 epochs total, 1-indexed 1..4).
    logged_epochs: list[int] = []
    trainer_cb = MultiStageTrainer(
        runtime=cpu_runtime,
        checkpoint_dir=tmp_path / "ckpt",
        progress_callback=lambda _name, rec, _tot: logged_epochs.append(rec.epoch),
    )
    res_full = trainer_cb.fit(
        model_name="toy",
        model=model,
        stages=[stage1, stage2],
        train_loader=train_loader,
        val_loader=val_loader,
        param_group_fn=_split_toy_params,
        force=True,
    )
    assert logged_epochs == [1, 2, 3, 4]
    assert res_full.history["epoch"].to_list() == [1, 2, 3, 4]
    assert res_full.history["stage"].to_list() == [
        "warmup_frozen",
        "warmup_frozen",
        "full_finetune",
        "full_finetune",
    ]
    assert 1 <= res_full.best_epoch <= 4
    assert res_full.best_weights_path.is_file()
    assert (tmp_path / "ckpt" / "toy" / "summary.json").is_file()
    assert any(
        not torch.equal(p_before, p_after)
        for p_before, p_after in zip(init_backbone, model.backbone.parameters(), strict=True)
    )

    # Without force=True, fit() skips retraining and reloads completed result.
    called_on_skip: list[int] = []
    trainer_skip = MultiStageTrainer(
        runtime=cpu_runtime,
        checkpoint_dir=tmp_path / "ckpt",
        progress_callback=lambda _name, rec, _tot: called_on_skip.append(rec.epoch),
    )
    res_skipped = trainer_skip.fit(
        model_name="toy",
        model=_TwoStageToyNet(in_features=8, num_classes=4),
        stages=[stage1, stage2],
        train_loader=train_loader,
        val_loader=val_loader,
        param_group_fn=_split_toy_params,
        force=False,
    )
    assert called_on_skip == []
    assert res_skipped.best_epoch == res_full.best_epoch
    assert math.isclose(res_skipped.best_val_acc, res_full.best_val_acc)


def test_multistage_trainer_resume_mid_run(cpu_runtime: RuntimeContext, tmp_path: Path) -> None:
    """Trainer resumes cleanly from resume_state.pt when summary.json is absent."""
    torch.manual_seed(11)
    train_loader = DataLoader(
        TensorDataset(torch.randn(16, 8), torch.arange(16) % 4),
        batch_size=8,
        shuffle=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.randn(8, 8), torch.arange(8) % 4),
        batch_size=4,
        shuffle=False,
    )

    stages = [
        StageConfig(name="s1", epochs=2, freeze_backbone=True, head_lr=1e-2),
        StageConfig(name="s2", epochs=2, freeze_backbone=False, backbone_lr=1e-3, head_lr=1e-2),
    ]

    # Run only Stage 1 (2 epochs), then remove summary.json to simulate interruption before Stage 2.
    ckpt_dir = tmp_path / "resume_ckpt"
    trainer = MultiStageTrainer(runtime=cpu_runtime, checkpoint_dir=ckpt_dir)
    trainer.fit(
        model_name="toy",
        model=_TwoStageToyNet(),
        stages=[stages[0]],
        train_loader=train_loader,
        val_loader=val_loader,
        param_group_fn=_split_toy_params,
    )
    (ckpt_dir / "toy" / "summary.json").unlink()

    resumed_epochs: list[int] = []
    trainer_resume = MultiStageTrainer(
        runtime=cpu_runtime,
        checkpoint_dir=ckpt_dir,
        progress_callback=lambda _name, rec, _tot: resumed_epochs.append(rec.epoch),
    )
    res_final = trainer_resume.fit(
        model_name="toy",
        model=_TwoStageToyNet(),
        stages=stages,
        train_loader=train_loader,
        val_loader=val_loader,
        param_group_fn=_split_toy_params,
    )
    assert resumed_epochs == [3, 4]
    assert res_final.history["epoch"].to_list() == [1, 2, 3, 4]
    assert (ckpt_dir / "toy" / "summary.json").is_file()

    with pytest.raises(ValueError, match="StageConfig"):
        trainer_resume.fit(
            model_name="empty",
            model=_TwoStageToyNet(),
            stages=[],
            train_loader=train_loader,
            val_loader=val_loader,
        )
