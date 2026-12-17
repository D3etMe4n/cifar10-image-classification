"""Model 01: Custom CNN built strictly from basic PyTorch layers."""

from __future__ import annotations

import torch
import torch.nn as nn

from vision_core.models.utils import LayerShapeRow, trace_layer_shapes


def _make_conv_stage(in_channels: int, out_channels: int) -> nn.Sequential:
    """Create a two-convolution VGG-style block with BatchNorm, ReLU, and MaxPool2d."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class CustomCIFAR10CNN(nn.Module):
    """Four-stage custom CNN for CIFAR-10 outputting raw 10-class logits."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stage1 = _make_conv_stage(3, 32)
        self.stage2 = _make_conv_stage(32, 64)
        self.stage3 = _make_conv_stage(64, 128)
        self.stage4 = _make_conv_stage(128, 256)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize convolutional, normalization, and linear layers from scratch."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for a batch of RGB images."""
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        return self.classifier(x)


def describe_custom_cnn(
    image_size: int = 96,
    num_classes: int = 10,
    max_depth: int = 1,
) -> list[LayerShapeRow]:
    """Trace layer output shapes and parameter counts for CustomCIFAR10CNN."""
    model = CustomCIFAR10CNN(num_classes=num_classes)
    return trace_layer_shapes(
        model,
        input_shape=(1, 3, image_size, image_size),
        max_depth=max_depth,
    )
