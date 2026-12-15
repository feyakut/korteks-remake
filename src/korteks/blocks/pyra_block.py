"""2D Pyra-Block and baseline convolutional blocks."""

from __future__ import annotations

import torch
import torch.nn as nn


class StandardConvBlock2D(nn.Module):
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
    """Parallel 5x5 and double 3x3 convolutions concatenated along channels."""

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
        out = torch.cat([self.branch_5x5(x), self.branch_3x3x2(x)], dim=1)
        return self.dropout(self.fuse(out))
