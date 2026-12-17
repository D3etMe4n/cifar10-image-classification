"""Models 02 & 03: ResNet18 variants (from scratch vs ImageNet pretrained fine-tuning)."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18_cifar10(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """Build ResNet18 with identical topology and a replaced 10-class linear head."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def split_backbone_head_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split parameters into (backbone_params, head_params) with zero overlap."""
    fc_module = getattr(model, "fc", None)
    if not isinstance(fc_module, nn.Module):
        raise ValueError("Expected ResNet model to expose an nn.Module 'fc' classification head.")

    head_params = list(fc_module.parameters())
    head_ids = {id(param) for param in head_params}
    backbone_params = [param for param in model.parameters() if id(param) not in head_ids]
    return backbone_params, head_params
