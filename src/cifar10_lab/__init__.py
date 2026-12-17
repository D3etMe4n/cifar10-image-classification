"""CIFAR-10 image classification assignment lab built on vision_core."""

from cifar10_lab.config import ExperimentConfig, load_config
from cifar10_lab.constants import (
    CIFAR10_CLASSES,
    CIFAR10_CLASSES_VI,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
)

__version__ = "0.1.0"

__all__ = [
    "CIFAR10_CLASSES",
    "CIFAR10_CLASSES_VI",
    "ExperimentConfig",
    "MODEL_DISPLAY_NAMES",
    "MODEL_NAMES",
    "__version__",
    "load_config",
]
