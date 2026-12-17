"""CIFAR-10 domain constants, class labels, normalization stats, and transform docs."""

from __future__ import annotations

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

CIFAR10_CLASSES_VI: dict[str, str] = {
    "airplane": "máy bay",
    "automobile": "ô tô",
    "bird": "chim",
    "cat": "mèo",
    "deer": "hươu",
    "dog": "chó",
    "frog": "ếch",
    "horse": "ngựa",
    "ship": "tàu thủy",
    "truck": "xe tải",
}

CIFAR10_ID_TO_VI: dict[int, str] = {
    idx: CIFAR10_CLASSES_VI[name] for idx, name in enumerate(CIFAR10_CLASSES)
}

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

MODEL_NAMES: tuple[str, ...] = (
    "custom_cnn",
    "resnet18_scratch",
    "resnet18_finetune",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "custom_cnn": "Custom CNN",
    "resnet18_scratch": "ResNet18 Scratch",
    "resnet18_finetune": "ResNet18 Fine-tune",
}

METRICS_CSV_COLUMNS: tuple[str, ...] = (
    "model_name",
    "display_name",
    "best_val_accuracy",
    "test_accuracy",
    "test_macro_precision",
    "test_macro_recall",
    "test_macro_f1",
    "total_params",
    "trainable_params",
    "training_time_min",
    "best_epoch",
    "model_size_mb",
)

TRANSFORM_EXPLANATIONS: list[dict[str, str]] = [
    {
        "name": "Resize((image_size, image_size))",
        "splits": "Train, Validation, Test",
        "purpose": (
            "Standardizes 32x32 CIFAR-10 images to the target spatial resolution (e.g., 96x96) "
            "consistently across all 3 models; upscaling adapts spatial receptive fields for "
            "ResNet18 without adding new information."
        ),
    },
    {
        "name": "RandomCrop(image_size, padding=max(4, image_size // 8), padding_mode='reflect')",
        "splits": "Train only",
        "purpose": (
            "Introduces small translation jitter with reflection padding so models learn "
            "shift-invariant object features without black border artifacts."
        ),
    },
    {
        "name": "RandomHorizontalFlip(p=0.5)",
        "splits": "Train only",
        "purpose": (
            "Doubles effective left-right orientation diversity for vehicles and animals "
            "while preserving semantic class labels."
        ),
    },
    {
        "name": "ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15)",
        "splits": "Train only",
        "purpose": (
            "Simulates mild lighting and color-saturation variations to reduce overfitting to "
            "background illumination."
        ),
    },
    {
        "name": "ToTensor()",
        "splits": "Train, Validation, Test",
        "purpose": (
            "Converts uint8 RGB PIL images [0, 255] into float32 CxHxW tensors in [0.0, 1.0]."
        ),
    },
    {
        "name": "Normalize(IMAGENET_MEAN, IMAGENET_STD)",
        "splits": "Train, Validation, Test",
        "purpose": (
            "Centers and scales RGB channels with ImageNet statistics ((0.485, 0.456, 0.406), "
            "(0.229, 0.224, 0.225)) across all 3 models for fair comparison and pretrained "
            "compatibility."
        ),
    },
]
