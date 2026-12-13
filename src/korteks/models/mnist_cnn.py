"""Simple 2D CNN classifier for MNIST comparing standard blocks vs. Pyra-Blocks."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from korteks.blocks import PyraBlock2D, Single5x5ConvBlock2D, StandardConvBlock2D

BlockType = Literal["standard_3x3x2", "single_5x5", "pyra", "pyra_fused"]


def _make_block(
    block_type: BlockType,
    in_channels: int,
    out_channels: int,
    dropout: float = 0.0,
) -> nn.Module:
    if block_type == "standard_3x3x2":
        return StandardConvBlock2D(in_channels, out_channels, dropout=dropout)
    if block_type == "single_5x5":
        return Single5x5ConvBlock2D(in_channels, out_channels, dropout=dropout)
    if block_type == "pyra":
        return PyraBlock2D(in_channels, out_channels, fuse_1x1=False, dropout=dropout)
    if block_type == "pyra_fused":
        return PyraBlock2D(in_channels, out_channels, fuse_1x1=True, dropout=dropout)
    raise ValueError(f"Unknown block_type: {block_type!r}")


class MNISTClassifier(nn.Module):
    """Three-stage CNN for 28x28 grayscale MNIST classification.

    All architectural choices (stage widths, downsampling, global pooling, and
    classification head) are held identical across block variants so that the
    comparison isolates the impact of the convolutional block itself.
    """

    def __init__(
        self,
        block_type: BlockType = "pyra",
        in_channels: int = 1,
        num_classes: int = 10,
        base_channels: int = 32,
        head_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.block_type = block_type
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.features = nn.Sequential(
            # Stage 1: 28x28 -> 14x14
            _make_block(block_type, in_channels, c1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 2: 14x14 -> 7x7
            _make_block(block_type, c1, c2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 3: 7x7 -> 1x1
            _make_block(block_type, c2, c3),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=head_dropout),
            nn.Linear(c3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_mnist_model(
    block_type: BlockType,
    base_channels: int = 32,
    head_dropout: float = 0.25,
) -> MNISTClassifier:
    """Factory helper for creating a configured MNISTClassifier."""
    return MNISTClassifier(
        block_type=block_type,
        base_channels=base_channels,
        head_dropout=head_dropout,
    )
