"""Separable 3D Pyra-Block (SP-Block) for SP-Net.

Combines the multi-scale parallel **Pyra-Block** design (5x5x5 || double 3x3x3)
with the multi-view **S3D** separable 3D residual blocks from Chen et al. (2018):
  - Deep fine-scale branch: Full-width double S3DBlock(kernel_size=3) preserving
    fine local boundaries (e.g., enhancing tumor rims).
  - Wide context branch:    Multi-view separable 5x5x5 extractor across axial,
    sagittal, and coronal planes for broad macro-scale context (e.g., edema).
  - Multi-scale fusion:     Channel concatenation -> 3D Squeeze-and-Excitation
    channel recalibration -> 1x1x1 projection added as a gated residual refinement.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from korteks.blocks.s3d_block import (
    S3DBlock,
    SeparableConv3d,
    _split_channels_three_ways,
)


class _MultiViewSeparable5x5(nn.Module):
    """Parallel axial/sagittal/coronal 5x5x5 separable 3D feature extractor."""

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
    """Lightweight 3D channel attention for adaptive multi-scale branch weighting."""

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
    """Full-width multi-scale Separable 3D Pyra-Block with SE channel fusion.

    Runs a full-width double ``S3DBlock(kernel_size=3)`` pathway in parallel
    with a multi-view separable ``5x5x5`` pathway, concatenates both along the
    channel axis, adaptively recalibrates the multi-scale channels via 3D
    Squeeze-and-Excitation, and projects back to ``out_channels`` as a learnable
    residual refinement on top of the fine-scale pathway.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Output feature channels (defaults to ``in_channels``; >= 6).
        branch_5x5_ratio: Width of the parallel 5x5x5 branch relative to
            ``out_channels`` (default 0.5, i.e., ``out_channels // 2``).
        fuse_1x1: Kept for API compatibility; always fuses concatenated channels
            back to ``out_channels`` via a 1x1x1 projection.
        dropout: Optional 3D spatial dropout probability.
        negative_slope: Negative slope for LeakyReLU activations.
    """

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

        # Full-width fine-scale double 3x3x3 separable pathway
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

        # Parallel wide-context 5x5x5 multi-view separable pathway
        self.branch_s3d_5x5 = _MultiViewSeparable5x5(
            in_channels=in_channels,
            out_channels=c5,
            negative_slope=negative_slope,
        )

        # Adaptive multi-scale channel weighting + 1x1x1 fusion back to out_ch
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
