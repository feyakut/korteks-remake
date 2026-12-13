"""S3D-UNet: Separable 3D U-Net for volumetric brain tumor segmentation.

NOTE: This module is a clean-room PyTorch recreation of S3D-UNet built strictly
for testing and head-to-head benchmarking against SP-Net.

Reference:
    Chen, W., Liu, B., Peng, S., Sun, J., & Qiao, X. (2018).
    "S3D-UNet: Separable 3D U-Net for Brain Tumor Segmentation."
    MICCAI Brainlesion Workshop (BrainLes 2018), LNCS 11384, pp. 358-368.

Default BraTS configuration:
  - Input:  (B, 4, D, H, W) — 4 MRI modalities (T1, T1ce, T2, FLAIR), typically 128^3 patches
  - Levels: 5 stages with channel progression [16, 32, 64, 128, 256]
  - Blocks: 1 S3D block at level 1 (entry/exit), 2 S3D blocks at levels 2-5
  - Output: (B, num_classes, D, H, W) raw segmentation logits
"""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn

from korteks.blocks.s3d_block import S3DBlock, TransitionDown3D, TransitionUp3D


def _make_s3d_stage(
    channels: int,
    num_blocks: int,
    kernel_size: int = 3,
    dropout: float = 0.0,
    negative_slope: float = 0.01,
) -> nn.Sequential:
    return nn.Sequential(
        *[
            S3DBlock(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                dropout=dropout,
                negative_slope=negative_slope,
            )
            for _ in range(num_blocks)
        ]
    )


class S3DUNet(nn.Module):
    """5-level Separable 3D U-Net (Chen et al., 2018) for brain tumor segmentation.

    Args:
        in_channels: Number of input MRI modalities (4 for BraTS: T1, T1ce, T2, FLAIR).
        num_classes: Number of output segmentation classes (4 for BraTS multi-class
            or 3 for overlapping multi-label WT/TC/ET regions).
        base_channels: Feature width at level 1; doubles at each encoder level.
        num_levels: Total number of resolution levels including bottleneck (default 5).
        kernel_size: Separable kernel size inside S3D blocks (default 3).
        dropout: Optional 3D spatial dropout inside S3D blocks.
        deep_supervision: If True, returns ``(main_logits, aux_logits_list)`` during
            ``model.train()`` for multi-scale deep supervision losses.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 16,
        num_levels: int = 5,
        kernel_size: int = 3,
        dropout: float = 0.0,
        deep_supervision: bool = False,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if num_levels < 2:
            raise ValueError(f"num_levels must be >= 2, got {num_levels}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_levels = num_levels
        self.deep_supervision = deep_supervision
        self.channels: List[int] = [base_channels * (2**i) for i in range(num_levels)]

        # Level 1 entry stem + 1 S3D block
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, self.channels[0], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels[0], affine=True),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

        # Encoder stages (Level 1 has 1 S3D block; Levels 2..L have 2 S3D blocks)
        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for level in range(num_levels):
            num_blocks = 1 if level == 0 else 2
            self.encoder_stages.append(
                _make_s3d_stage(
                    channels=self.channels[level],
                    num_blocks=num_blocks,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            )
            if level < num_levels - 1:
                self.downsamples.append(
                    TransitionDown3D(
                        self.channels[level],
                        self.channels[level + 1],
                        negative_slope=negative_slope,
                    )
                )

        # Decoder stages (mirroring encoder from bottleneck back to Level 1)
        self.upsamples = nn.ModuleList()
        self.skip_fusions = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        self.aux_heads = nn.ModuleList()

        for level in range(num_levels - 2, -1, -1):
            in_ch = self.channels[level + 1]
            out_ch = self.channels[level]
            num_blocks = 1 if level == 0 else 2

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
            self.decoder_stages.append(
                _make_s3d_stage(
                    channels=out_ch,
                    num_blocks=num_blocks,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            )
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


def build_s3d_unet(
    in_channels: int = 4,
    num_classes: int = 4,
    base_channels: int = 16,
    num_levels: int = 5,
    dropout: float = 0.0,
    deep_supervision: bool = False,
) -> S3DUNet:
    """Factory helper for creating an S3D-UNet segmentation model."""
    return S3DUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
        num_levels=num_levels,
        dropout=dropout,
        deep_supervision=deep_supervision,
    )
