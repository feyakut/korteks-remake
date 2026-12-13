"""Unit tests for 3D S3D blocks and S3D-UNet segmentation architecture."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from korteks.blocks import S3DBlock, SeparableConv3d
from korteks.models import S3DUNet, build_s3d_unet


class TestS3DBlocksAndUNet(unittest.TestCase):
    def test_separable_conv3d_orientations_and_kernels(self) -> None:
        x = torch.randn(1, 8, 12, 12, 12)
        for orientation in ("axial", "sagittal", "coronal"):
            for k in (3, 5):
                layer = SeparableConv3d(8, 12, kernel_size=k, orientation=orientation)
                out = layer(x)
                self.assertEqual(out.shape, (1, 12, 12, 12, 12))

    def test_s3d_block_shapes_and_parameter_efficiency(self) -> None:
        x = torch.randn(1, 32, 16, 16, 16)
        block_same = S3DBlock(32, 32)
        block_proj = S3DBlock(32, 64)
        self.assertEqual(block_same(x).shape, (1, 32, 16, 16, 16))
        self.assertEqual(block_proj(x).shape, (1, 64, 16, 16, 16))

        # Verify S3DBlock has drastically fewer parameters than a standard double 3x3x3 conv block
        std_double_3d = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(64, affine=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(64, affine=True),
            nn.LeakyReLU(inplace=True),
        )
        s3d_params = sum(p.numel() for p in S3DBlock(64, 64).parameters())
        std_params = sum(p.numel() for p in std_double_3d.parameters())
        self.assertLess(s3d_params, std_params * 0.25)

    def test_s3d_unet_forward_and_backward(self) -> None:
        # Compact 32^3 BraTS-style 4-modality patch (full 5-level architecture)
        model = build_s3d_unet(in_channels=4, num_classes=4, base_channels=16, num_levels=5)
        x = torch.randn(1, 4, 32, 32, 32)
        logits = model(x)
        self.assertEqual(logits.shape, (1, 4, 32, 32, 32))
        logits.mean().backward()

    def test_s3d_unet_non_power_of_two_input_shape(self) -> None:
        model = S3DUNet(in_channels=4, num_classes=3, base_channels=8, num_levels=4)
        x = torch.randn(1, 4, 26, 30, 22)
        logits = model(x)
        self.assertEqual(logits.shape, (1, 3, 26, 30, 22))

    def test_s3d_unet_deep_supervision(self) -> None:
        model = S3DUNet(
            in_channels=4,
            num_classes=4,
            base_channels=8,
            num_levels=4,
            deep_supervision=True,
        )
        x = torch.randn(1, 4, 16, 16, 16)

        model.train()
        main_out, aux_outs = model(x)
        self.assertEqual(main_out.shape, (1, 4, 16, 16, 16))
        self.assertEqual(len(aux_outs), 2)
        self.assertEqual(aux_outs[0].shape, (1, 4, 4, 4, 4))
        self.assertEqual(aux_outs[1].shape, (1, 4, 8, 8, 8))

        model.eval()
        eval_out = model(x)
        self.assertIsInstance(eval_out, torch.Tensor)
        self.assertEqual(eval_out.shape, (1, 4, 16, 16, 16))


if __name__ == "__main__":
    unittest.main()
