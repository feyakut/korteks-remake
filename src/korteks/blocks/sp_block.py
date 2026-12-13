"""Separable 3D Pyra-Block (SP-Block) for SP-Net.

Combines the multi-scale parallel **Pyra-Block** design (5x5x5 || double 3x3x3)
with the multi-view **S3D** separable 3D residual blocks from Chen et al. (2018):
  - Wide separable branch: S3DBlock(kernel_size=5)
  - Deep separable branch: S3DBlock(kernel_size=3) -> S3DBlock(kernel_size=3)
  - Concatenation along channels -> optional 1x1x1 fusion + residual shortcut

This gives SP-Net simultaneous wide-context (5x5x5) and fine-grained
hierarchical (2x 3x3x3) 3D receptive fields across axial, sagittal, and coronal
views at a fraction of the parameter and memory cost of dense 3D convolutions.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from korteks.blocks.s3d_block import S3DBlock


class SeparablePyraBlock3D(nn.Module):
    """Multi-scale Separable 3D Pyra-Block (S3D 5x5x5 || double S3D 3x3x3).

    Splits ``out_channels`` across two parallel separable 3D pathways:
      1. ``branch_s3d_5x5``: Single multi-view S3D block with 5x5x5 factorized
         axial/sagittal/coronal kernels.
      2. ``branch_s3d_3x3x2``: Two stacked multi-view S3D blocks with 3x3x3
         factorized kernels.

    Their feature maps are concatenated along ``dim=1`` to match ``out_channels``,
    optionally mixed with a 1x1x1 fusion layer, and combined with a residual
    shortcut connection.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Total output feature channels (defaults to ``in_channels``;
            must be >= 6 so each branch has >= 3 channels for 3 orthogonal views).
        branch_5x5_ratio: Fraction of ``out_channels`` assigned to the 5x5x5 branch.
        fuse_1x1: If True, apply a 1x1x1 Conv3d + InstanceNorm3d after concatenation
            for immediate cross-branch mixing.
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
                f"SeparablePyraBlock3D requires out_channels >= 6 (3 per branch), got {out_ch}"
            )
        if not (0.0 < branch_5x5_ratio < 1.0):
            raise ValueError(
                f"branch_5x5_ratio must be in (0, 1), got {branch_5x5_ratio}"
            )

        c5 = max(3, min(out_ch - 3, int(round(out_ch * branch_5x5_ratio))))
        c3 = out_ch - c5
        self.c5 = c5
        self.c3 = c3

        self.branch_s3d_5x5 = S3DBlock(
            in_channels=in_channels,
            out_channels=c5,
            kernel_size=5,
            dropout=dropout,
            negative_slope=negative_slope,
        )

        self.branch_s3d_3x3x2 = nn.Sequential(
            S3DBlock(
                in_channels=in_channels,
                out_channels=c3,
                kernel_size=3,
                dropout=dropout,
                negative_slope=negative_slope,
            ),
            S3DBlock(
                in_channels=c3,
                out_channels=c3,
                kernel_size=3,
                dropout=dropout,
                negative_slope=negative_slope,
            ),
        )

        self.fuse: nn.Module = (
            nn.Sequential(
                nn.Conv3d(out_ch, out_ch, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
            if fuse_1x1
            else nn.InstanceNorm3d(out_ch, affine=True)
        )
        self.dropout: nn.Module = nn.Dropout3d(p=dropout) if dropout > 0.0 else nn.Identity()

        self.shortcut: nn.Module = (
            nn.Identity()
            if in_channels == out_ch
            else nn.Sequential(
                nn.Conv3d(in_channels, out_ch, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
        )
        self.out_act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out_5x5 = self.branch_s3d_5x5(x)
        out_3x3x2 = self.branch_s3d_3x3x2(x)
        fused = torch.cat([out_5x5, out_3x3x2], dim=1)
        fused = self.dropout(self.fuse(fused))
        return self.out_act(fused + residual)
