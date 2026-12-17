"""Unified factory registry for all mandatory CIFAR-10 models."""

from __future__ import annotations

import torch.nn as nn

from cifar10_lab.constants import MODEL_NAMES
from cifar10_lab.models.custom_cnn import CustomCIFAR10CNN
from cifar10_lab.models.resnet import build_resnet18_cifar10, split_backbone_head_params
from vision_core.training.trainer import ParamGroupFn


def build_model(
    model_name: str,
    pretrained: bool | None = None,
    num_classes: int = 10,
) -> tuple[nn.Module, ParamGroupFn | None]:
    """Instantiate a registered CIFAR-10 model and optional backbone/head splitter."""
    if model_name == "custom_cnn":
        if pretrained is True:
            raise ValueError(
                "custom_cnn must be trained from scratch (pretrained=True is invalid)."
            )
        return CustomCIFAR10CNN(num_classes=num_classes), None

    if model_name == "resnet18_scratch":
        if pretrained is True:
            raise ValueError(
                "resnet18_scratch must be trained from scratch (pretrained=True is invalid)."
            )
        return (
            build_resnet18_cifar10(num_classes=num_classes, pretrained=False),
            split_backbone_head_params,
        )

    if model_name == "resnet18_finetune":
        use_pretrained = True if pretrained is None else pretrained
        return (
            build_resnet18_cifar10(num_classes=num_classes, pretrained=use_pretrained),
            split_backbone_head_params,
        )

    raise ValueError(f"Unknown model_name {model_name!r}; expected one of {MODEL_NAMES}.")
