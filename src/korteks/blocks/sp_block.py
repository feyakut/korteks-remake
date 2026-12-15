"""Separable 3D Pyra-Block (SP-Block) for SP-Net."""

from __future__ import annotations

import torch
import torch.nn as nn

from korteks.blocks.s3d_block import (
    S3DBlock,
    SeparableConv3d,
    _split_channels_three_ways,
)


class _MultiViewSeparable5x5(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        c_ax, c_sag, c_cor = _split_channels_three_ways(out_channels)

        self.axial = nn.Sequential(
            nn.Conv3d(in_channels, c_ax, kernel_size=1, bias=False),
            nn.InstanceNorm3d(c_ax, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            SeparableConv3d(c_ax, c_ax, kernel_size=5, orientation="axial", negative_slope=negative_slope),
        )
        self.sagittal = nn.Sequential(
            nn.Conv3d(in_channels, c_sag, kernel_size=1, bias=False),
            nn.InstanceNorm3d(c_sag, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            SeparableConv3d(c_sag, c_sag, kernel_size=5, orientation="sagittal", negative_slope=negative_slope),
        )
        self.coronal = nn.Sequential(
            nn.Conv3d(in_channels, c_cor, kernel_size=1, bias=False),
            nn.InstanceNorm3d(c_cor, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            SeparableConv3d(c_cor, c_cor, kernel_size=5, orientation="coronal", negative_slope=negative_slope),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.axial(x), self.sagittal(x), self.coronal(x)], dim=1)


class _SqueezeExcite3D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class SeparablePyraBlock3D(nn.Module):
    """Parallel double S3D-3x3x3 and multi-view separable 5x5x5 with SE channel fusion."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        branch_5x5_ratio: float = 0.5,
        fuse_1x1: bool = True,
        dropout: float = 0.0,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        out_ch = in_channels if out_channels is None else out_channels
        if out_ch < 6:
            raise ValueError(
                f"SeparablePyraBlock3D requires out_channels >= 6, got {out_ch}"
            )
        if not (0.0 < branch_5x5_ratio <= 1.0):
            raise ValueError(
                f"branch_5x5_ratio must be in (0, 1], got {branch_5x5_ratio}"
            )

        c5 = max(3, int(round(out_ch * branch_5x5_ratio)))
        self.c3 = out_ch
        self.c5 = c5
        cat_ch = out_ch + c5

        self.branch_s3d_3x3x2 = nn.Sequential(
            S3DBlock(
                in_channels=in_channels,
                out_channels=out_ch,
                kernel_size=3,
                dropout=dropout,
                negative_slope=negative_slope,
            ),
            S3DBlock(
                in_channels=out_ch,
                out_channels=out_ch,
                kernel_size=3,
                dropout=dropout,
                negative_slope=negative_slope,
            ),
        )
        self.branch_s3d_5x5 = _MultiViewSeparable5x5(
            in_channels=in_channels,
            out_channels=c5,
            negative_slope=negative_slope,
        )

        self.se = _SqueezeExcite3D(cat_ch, reduction=4)
        self.fuse = nn.Sequential(
            nn.Conv3d(cat_ch, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
        )
        self.dropout: nn.Module = nn.Dropout3d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.residual_scale = nn.Parameter(torch.full((1, out_ch, 1, 1, 1), 0.5))
        self.out_act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_3x3x2 = self.branch_s3d_3x3x2(x)
        out_5x5 = self.branch_s3d_5x5(x)
        multi_scale = self.se(torch.cat([out_3x3x2, out_5x5], dim=1))
        fused = self.dropout(self.fuse(multi_scale))
        return self.out_act(out_3x3x2 + self.residual_scale * fused)
