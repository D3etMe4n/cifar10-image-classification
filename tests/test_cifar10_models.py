"""Unit tests for CustomCIFAR10CNN, ResNet18 variants, and model registry."""

from __future__ import annotations

import pytest
import torch

from cifar10_lab.models import (
    MODEL_NAMES,
    CustomCIFAR10CNN,
    build_model,
    build_resnet18_cifar10,
    describe_custom_cnn,
    split_backbone_head_params,
)
from vision_core.models.utils import count_parameters, trace_layer_shapes


@pytest.mark.parametrize("image_size", [96, 64, 32])
def test_custom_cnn_forward_shapes_and_params(image_size: int) -> None:
    model = CustomCIFAR10CNN(num_classes=10)
    summary = count_parameters(model)
    assert summary.total_params == 1_207_402
    assert summary.trainable_params == 1_207_402
    assert summary.frozen_params == 0

    x = torch.randn(2, 3, image_size, image_size)
    logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_describe_custom_cnn_shapes() -> None:
    rows_top = describe_custom_cnn(image_size=96, max_depth=1)
    assert [row.layer_name for row in rows_top] == [
        "stage1",
        "stage2",
        "stage3",
        "stage4",
        "pool",
        "classifier",
    ]
    assert [row.output_shape for row in rows_top] == [
        (1, 32, 48, 48),
        (1, 64, 24, 24),
        (1, 128, 12, 12),
        (1, 256, 6, 6),
        (1, 256, 1, 1),
        (1, 10),
    ]

    rows_leaf = describe_custom_cnn(image_size=96, max_depth=2)
    assert len(rows_leaf) > len(rows_top)
    assert rows_leaf[-1].output_shape == (1, 10)


def test_resnet18_variants_share_identical_architecture_and_split() -> None:
    scratch_model, scratch_splitter = build_model("resnet18_scratch", pretrained=False)
    finetune_model, finetune_splitter = build_model("resnet18_finetune", pretrained=False)

    assert scratch_splitter is split_backbone_head_params
    assert finetune_splitter is split_backbone_head_params

    scratch_params = count_parameters(scratch_model)
    finetune_params = count_parameters(finetune_model)
    assert scratch_params.total_params == 11_181_642
    assert finetune_params.total_params == scratch_params.total_params

    scratch_shapes = trace_layer_shapes(scratch_model, input_shape=(1, 3, 96, 96), max_depth=1)
    finetune_shapes = trace_layer_shapes(finetune_model, input_shape=(1, 3, 96, 96), max_depth=1)
    assert scratch_shapes == finetune_shapes

    backbone_params, head_params = split_backbone_head_params(scratch_model)
    backbone_ids = {id(p) for p in backbone_params}
    head_ids = {id(p) for p in head_params}
    all_ids = {id(p) for p in scratch_model.parameters()}

    assert backbone_ids.isdisjoint(head_ids)
    assert backbone_ids | head_ids == all_ids
    assert sum(p.numel() for p in head_params) == 5_130
    assert sum(p.numel() for p in backbone_params) == 11_176_512


def test_build_model_validation_and_registry_names() -> None:
    assert MODEL_NAMES == ("custom_cnn", "resnet18_scratch", "resnet18_finetune")

    custom_model, custom_splitter = build_model("custom_cnn")
    assert isinstance(custom_model, CustomCIFAR10CNN)
    assert custom_splitter is None

    resnet_direct = build_resnet18_cifar10(num_classes=10, pretrained=False)
    assert count_parameters(resnet_direct).total_params == 11_181_642

    with pytest.raises(ValueError, match="custom_cnn"):
        build_model("custom_cnn", pretrained=True)

    with pytest.raises(ValueError, match="resnet18_scratch"):
        build_model("resnet18_scratch", pretrained=True)

    with pytest.raises(ValueError, match="Unknown model_name"):
        build_model("vgg16")
