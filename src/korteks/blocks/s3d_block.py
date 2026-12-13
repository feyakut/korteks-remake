"""Separable 3D (S3D) convolutional blocks for volumetric segmentation.

Implements the multi-view separable 3D residual inception block introduced in:
    Chen, W., Liu, B., Peng, S., Sun, J., & Qiao, X. (2018).
    "S3D-UNet: Separable 3D U-Net for Brain Tumor Segmentation."
    MICCAI Brainlesion Workshop (BrainLes 2018), LNCS 11384, pp. 358-368.

Each S3D block factorizes 3D convolutions into three parallel orthogonal view
branches — axial, sagittal, and coronal — each combining an in-plane 2D slice
convolution with a through-plane 1D convolution, followed by channel fusion
and a residual skip connection.
"""

from __future__ import annotations

from typing import Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Orientation = Literal["axial", "sagittal", "coronal"]


def _split_channels_three_ways(total_channels: int) -> Tuple[int, int, int]:
    """Split ``total_channels`` as evenly as possible across 3 branches."""
    if total_channels < 3:
        raise ValueError(f"S3DBlock requires channels >= 3, got {total_channels}")
    base = total_channels // 3
    rem = total_channels % 3
    return (
        base + (1 if rem >= 1 else 0),
        base + (1 if rem >= 2 else 0),
        base,
    )


class SeparableConv3d(nn.Module):
    """Anisotropic 2D+1D separable 3D convolution along an anatomical plane.

    Factorizes a ``k x k x k`` 3D kernel into an in-plane 2D convolution
    followed by an orthogonal 1D convolution, each normalized with
    ``InstanceNorm3d`` and activated with ``LeakyReLU``:
      - ``axial``:    (1, k, k) -> (k, 1, 1)
      - ``sagittal``: (k, 1, k) -> (1, k, 1)
      - ``coronal``:  (k, k, 1) -> (1, 1, k)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        orientation: Orientation = "axial",
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")

        pad = kernel_size // 2
        if orientation == "axial":
            k2d, p2d = (1, kernel_size, kernel_size), (0, pad, pad)
            k1d, p1d = (kernel_size, 1, 1), (pad, 0, 0)
        elif orientation == "sagittal":
            k2d, p2d = (kernel_size, 1, kernel_size), (pad, 0, pad)
            k1d, p1d = (1, kernel_size, 1), (0, pad, 0)
        elif orientation == "coronal":
            k2d, p2d = (kernel_size, kernel_size, 1), (pad, pad, 0)
            k1d, p1d = (1, 1, kernel_size), (0, 0, pad)
        else:
            raise ValueError(f"Unknown orientation: {orientation!r}")

        self.conv_2d = nn.Conv3d(
            in_channels, out_channels, kernel_size=k2d, padding=p2d, bias=False
        )
        self.norm_2d = nn.InstanceNorm3d(out_channels, affine=True)
        self.act_2d = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

        self.conv_1d = nn.Conv3d(
            out_channels, out_channels, kernel_size=k1d, padding=p1d, bias=False
        )
        self.norm_1d = nn.InstanceNorm3d(out_channels, affine=True)
        self.act_1d = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act_2d(self.norm_2d(self.conv_2d(x)))
        x = self.act_1d(self.norm_1d(self.conv_1d(x)))
        return x


class S3DBlock(nn.Module):
    """Multi-view Separable 3D residual inception block (Chen et al., 2018).

    Processes the input volume in parallel across axial, sagittal, and coronal
    separable branches, concatenates and fuses their features with a 1x1x1
    projection, and adds a residual shortcut.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        kernel_size: int = 3,
        dropout: float = 0.0,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        out_ch = in_channels if out_channels is None else out_channels
        c_ax, c_sag, c_cor = _split_channels_three_ways(out_ch)

        self.axial_branch = nn.Sequential(
            nn.Conv3d(in_channels, c_ax, kernel_size=1, bias=False),
            nn.InstanceNorm3d(c_ax, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            SeparableConv3d(c_ax, c_ax, kernel_size=kernel_size, orientation="axial", negative_slope=negative_slope),
        )
        self.sagittal_branch = nn.Sequential(
            nn.Conv3d(in_channels, c_sag, kernel_size=1, bias=False),
            nn.InstanceNorm3d(c_sag, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            SeparableConv3d(c_sag, c_sag, kernel_size=kernel_size, orientation="sagittal", negative_slope=negative_slope),
        )
        self.coronal_branch = nn.Sequential(
            nn.Conv3d(in_channels, c_cor, kernel_size=1, bias=False),
            nn.InstanceNorm3d(c_cor, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            SeparableConv3d(c_cor, c_cor, kernel_size=kernel_size, orientation="coronal", negative_slope=negative_slope),
        )

        self.fuse = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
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
        fused = torch.cat(
            [
                self.axial_branch(x),
                self.sagittal_branch(x),
                self.coronal_branch(x),
            ],
            dim=1,
        )
        fused = self.dropout(self.fuse(fused))
        return self.out_act(fused + residual)


class TransitionDown3D(nn.Module):
    """3D encoder downsampling: stride-2 3x3x3 conv -> InstanceNorm -> LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransitionUp3D(nn.Module):
    """3D decoder upsampling: stride-2 3x3x3 transposed conv -> InstanceNorm -> LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose3d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                bias=False,
            ),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

    def forward(self, x: torch.Tensor, target_shape: Tuple[int, int, int] | None = None) -> torch.Tensor:
        out = self.up(x)
        if target_shape is not None and out.shape[2:] != target_shape:
            out = F.interpolate(out, size=target_shape, mode="trilinear", align_corners=False)
        return out
