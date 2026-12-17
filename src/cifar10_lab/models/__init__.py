"""CIFAR-10 model definitions and factory registry."""

from cifar10_lab.constants import MODEL_NAMES
from cifar10_lab.models.custom_cnn import CustomCIFAR10CNN, describe_custom_cnn
from cifar10_lab.models.registry import build_model
from cifar10_lab.models.resnet import build_resnet18_cifar10, split_backbone_head_params

__all__ = [
    "CustomCIFAR10CNN",
    "MODEL_NAMES",
    "build_model",
    "build_resnet18_cifar10",
    "describe_custom_cnn",
    "split_backbone_head_params",
]
