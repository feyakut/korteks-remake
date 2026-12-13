"""SP-Net (Separable Pyra-Net) for 3D brain tumor segmentation.

Reconstructs the **SP-Net** architecture originally developed for KORTEKS
(TÜBİTAK 2204-A):
  - Combines the 5-level U-Net topology and multi-view S3D separable blocks of
    S3D-UNet (Chen et al., 2018) with multi-scale **Pyra-Blocks** (parallel
    5x5x5 and double 3x3x3 separable pathways concatenated along channels).
  - Uses lightweight entry and exit optimization blocks at the full-resolution
    first/last stages (Level 1) to reduce memory and compute overhead on
    resource-constrained hardware, while deploying ``SeparablePyraBlock3D``
    across all deeper encoder, bottleneck, and decoder levels.

Default BraTS configuration:
  - Input:  (B, 4, D, H, W) — 4 MRI modalities (T1, T1ce, T2, FLAIR)
  - Levels: 5 stages with channel progression [16, 32, 64, 128, 256]
  - Output: (B, num_classes, D, H, W) raw segmentation logits
"""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn

from korteks.blocks.s3d_block import S3DBlock, TransitionDown3D, TransitionUp3D
from korteks.blocks.sp_block import SeparablePyraBlock3D


def _make_sp_stage(
    channels: int,
    num_blocks: int,
    branch_5x5_ratio: float = 0.5,
    fuse_1x1: bool = True,
    dropout: float = 0.0,
    negative_slope: float = 0.01,
) -> nn.Sequential:
    return nn.Sequential(
        *[
            SeparablePyraBlock3D(
                in_channels=channels,
                out_channels=channels,
                branch_5x5_ratio=branch_5x5_ratio,
                fuse_1x1=fuse_1x1,
                dropout=dropout,
                negative_slope=negative_slope,
            )
            for _ in range(num_blocks)
        ]
    )


class SPNet(nn.Module):
    """5-level Separable Pyra-Net (SP-Net) for 3D brain tumor segmentation.

    Args:
        in_channels: Number of input MRI modalities (4 for BraTS).
        num_classes: Number of output segmentation classes (4 multi-class or
            3 overlapping WT/TC/ET regions).
        base_channels: Feature width at Level 1; doubles at each encoder level.
        num_levels: Total number of resolution levels including bottleneck (default 5).
        blocks_per_stage: Number of ``SeparablePyraBlock3D`` blocks at each deep
            level (default 1, since each SP-Block already contains parallel
            S3D-5x5x5 and double S3D-3x3x3 pathways).
        lightweight_io_blocks: If True (default, matching the KORTEKS report),
            use a lightweight single ``S3DBlock(kernel_size=3)`` at the full-
            resolution entry and exit stages (Level 1) for compute/VRAM efficiency.
            If False, use ``SeparablePyraBlock3D`` at Level 1 as well.
        branch_5x5_ratio: Channel fraction for the 5x5x5 branch in each SP-Block.
        fuse_1x1: Whether each SP-Block applies a 1x1x1 cross-branch fusion conv.
        dropout: Optional 3D spatial dropout probability.
        deep_supervision: If True, returns ``(main_logits, aux_logits_list)``
            during ``model.train()``.
        negative_slope: Negative slope for LeakyReLU activations.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 16,
        num_levels: int = 5,
        blocks_per_stage: int = 1,
        lightweight_io_blocks: bool = True,
        branch_5x5_ratio: float = 0.5,
        fuse_1x1: bool = True,
        dropout: float = 0.0,
        deep_supervision: bool = False,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if num_levels < 2:
            raise ValueError(f"num_levels must be >= 2, got {num_levels}")
        if blocks_per_stage < 1:
            raise ValueError(f"blocks_per_stage must be >= 1, got {blocks_per_stage}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_levels = num_levels
        self.lightweight_io_blocks = lightweight_io_blocks
        self.deep_supervision = deep_supervision
        self.channels: List[int] = [base_channels * (2**i) for i in range(num_levels)]

        # Entry stem projecting input modalities to base_channels
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, self.channels[0], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels[0], affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

        # Encoder stages
        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for level in range(num_levels):
            ch = self.channels[level]
            if level == 0 and lightweight_io_blocks:
                # Lightweight entry optimization block at full resolution
                stage: nn.Module = S3DBlock(
                    in_channels=ch,
                    out_channels=ch,
                    kernel_size=3,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            else:
                stage = _make_sp_stage(
                    channels=ch,
                    num_blocks=blocks_per_stage,
                    branch_5x5_ratio=branch_5x5_ratio,
                    fuse_1x1=fuse_1x1,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            self.encoder_stages.append(stage)

            if level < num_levels - 1:
                self.downsamples.append(
                    TransitionDown3D(
                        ch,
                        self.channels[level + 1],
                        negative_slope=negative_slope,
                    )
                )

        # Decoder stages
        self.upsamples = nn.ModuleList()
        self.skip_fusions = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        self.aux_heads = nn.ModuleList()

        for level in range(num_levels - 2, -1, -1):
            in_ch = self.channels[level + 1]
            out_ch = self.channels[level]

            self.upsamples.append(
                TransitionUp3D(in_ch, out_ch, negative_slope=negative_slope)
            )
            self.skip_fusions.append(
                nn.Sequential(
                    nn.Conv3d(out_ch * 2, out_ch, kernel_size=1, bias=False),
                    nn.InstanceNorm3d(out_ch, affine=True),
                    nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
                )
            )

            if level == 0 and lightweight_io_blocks:
                # Lightweight exit optimization block at full resolution
                dec_stage: nn.Module = S3DBlock(
                    in_channels=out_ch,
                    out_channels=out_ch,
                    kernel_size=3,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            else:
                dec_stage = _make_sp_stage(
                    channels=out_ch,
                    num_blocks=blocks_per_stage,
                    branch_5x5_ratio=branch_5x5_ratio,
                    fuse_1x1=fuse_1x1,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            self.decoder_stages.append(dec_stage)

            if deep_supervision and level > 0:
                self.aux_heads.append(nn.Conv3d(out_ch, num_classes, kernel_size=1))

        # Final 1x1x1 segmentation head (raw logits)
        self.head = nn.Conv3d(self.channels[0], num_classes, kernel_size=1)

    def forward(
        self, x: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        skips: List[torch.Tensor] = []

        # Contracting path
        h = self.stem(x)
        for level in range(self.num_levels):
            h = self.encoder_stages[level](h)
            if level < self.num_levels - 1:
                skips.append(h)
                h = self.downsamples[level](h)

        # Expanding path
        aux_outputs: List[torch.Tensor] = []
        for idx, (up, fuse, stage) in enumerate(
            zip(self.upsamples, self.skip_fusions, self.decoder_stages)
        ):
            skip = skips[-(idx + 1)]
            h = up(h, target_shape=skip.shape[2:])
            h = fuse(torch.cat([h, skip], dim=1))
            h = stage(h)

            if self.deep_supervision and self.training and idx < len(self.aux_heads):
                aux_outputs.append(self.aux_heads[idx](h))

        logits = self.head(h)
        if self.deep_supervision and self.training:
            return logits, aux_outputs
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_sp_net(
    in_channels: int = 4,
    num_classes: int = 4,
    base_channels: int = 16,
    num_levels: int = 5,
    blocks_per_stage: int = 1,
    lightweight_io_blocks: bool = True,
    dropout: float = 0.0,
    deep_supervision: bool = False,
) -> SPNet:
    """Factory helper for creating an SP-Net (Separable Pyra-Net) model."""
    return SPNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
        num_levels=num_levels,
        blocks_per_stage=blocks_per_stage,
        lightweight_io_blocks=lightweight_io_blocks,
        dropout=dropout,
        deep_supervision=deep_supervision,
    )
