"""2D Pyra-Block and baseline convolutional blocks.

In standard CNN and U-Net architectures, two stacked 3x3 convolutions are
commonly used in place of a single 5x5 convolution (achieving the same 5x5
effective receptive field with added nonlinearity).

A **Pyra-Block** runs both pathways in parallel on the same input feature map
and concatenates their outputs along the channel dimension:
    - Wide branch:  Conv2d(5x5) -> BatchNorm -> ReLU
    - Deep branch:  Conv2d(3x3) -> BatchNorm -> ReLU -> Conv2d(3x3) -> BatchNorm -> ReLU
    - Output:       Concat([wide, deep], dim=1)  [optionally followed by 1x1 fusion]

This 2D implementation serves as the foundational building block validated on
MNIST before extending to 3D Pyra-Net and Separable Pyra-Net (SP-Net) for
volumetric brain tumor segmentation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class StandardConvBlock2D(nn.Module):
    """Standard double 3x3 convolutional block: (Conv3x3 -> BN -> ReLU) x 2."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Single5x5ConvBlock2D(nn.Module):
    """Single 5x5 convolutional block ablation: Conv5x5 -> BN -> ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PyraBlock2D(nn.Module):
    """Multi-scale parallel Pyra-Block (5x5 || double 3x3 -> Concat).

    Splits ``out_channels`` across two parallel branches:
      1. ``branch_5x5``: Single 5x5 convolution capturing broad single-step spatial context.
      2. ``branch_3x3x2``: Two stacked 3x3 convolutions capturing finer hierarchical
         features with an identical 5x5 effective receptive field and extra nonlinearity.

    Their feature maps are concatenated along the channel axis to produce exactly
    ``out_channels`` channels, making ``PyraBlock2D`` a direct drop-in replacement
    for ``StandardConvBlock2D``.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Total number of output feature channels (must be >= 2).
        branch_5x5_ratio: Fraction of ``out_channels`` allocated to the 5x5 branch.
        fuse_1x1: If True, apply a 1x1 Conv -> BN -> ReLU after concatenation for
            immediate cross-branch channel mixing.
        dropout: Optional 2D spatial dropout probability applied at block output.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        branch_5x5_ratio: float = 0.5,
        fuse_1x1: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if out_channels < 2:
            raise ValueError(f"PyraBlock2D requires out_channels >= 2, got {out_channels}")
        if not (0.0 < branch_5x5_ratio < 1.0):
            raise ValueError(
                f"branch_5x5_ratio must be in (0, 1), got {branch_5x5_ratio}"
            )

        c5 = max(1, min(out_channels - 1, int(round(out_channels * branch_5x5_ratio))))
        c3 = out_channels - c5
        self.c5 = c5
        self.c3 = c3

        self.branch_5x5 = nn.Sequential(
            nn.Conv2d(in_channels, c5, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(c5),
            nn.ReLU(inplace=True),
        )

        self.branch_3x3x2 = nn.Sequential(
            nn.Conv2d(in_channels, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )

        self.fuse: nn.Module = (
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            if fuse_1x1
            else nn.Identity()
        )
        self.dropout: nn.Module = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_5x5 = self.branch_5x5(x)
        out_3x3x2 = self.branch_3x3x2(x)
        out = torch.cat([out_5x5, out_3x3x2], dim=1)
        out = self.fuse(out)
        return self.dropout(out)
