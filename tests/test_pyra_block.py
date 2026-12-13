"""Unit tests for 2D Pyra-Blocks and MNIST CNN architectures."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from korteks.blocks import PyraBlock2D, Single5x5ConvBlock2D, StandardConvBlock2D
from korteks.models import build_mnist_model


class TestPyraBlock2D(unittest.TestCase):
    def test_output_shapes_match_standard_block(self) -> None:
        x = torch.randn(4, 16, 28, 28)
        std = StandardConvBlock2D(16, 32)
        s5 = Single5x5ConvBlock2D(16, 32)
        pyra = PyraBlock2D(16, 32, fuse_1x1=False)
        pyra_fused = PyraBlock2D(16, 32, fuse_1x1=True)

        for block in (std, s5, pyra, pyra_fused):
            out = block(x)
            self.assertEqual(out.shape, (4, 32, 28, 28))

    def test_odd_channel_split(self) -> None:
        block = PyraBlock2D(8, 15)
        self.assertEqual(block.c5 + block.c3, 15)
        x = torch.randn(2, 8, 14, 14)
        self.assertEqual(block(x).shape, (2, 15, 14, 14))

    def test_parameter_efficiency_when_doubling_channels(self) -> None:
        std_params = sum(p.numel() for p in StandardConvBlock2D(32, 64).parameters())
        pyra_params = sum(p.numel() for p in PyraBlock2D(32, 64, fuse_1x1=False).parameters())
        self.assertLess(pyra_params, std_params)

    def test_mnist_models_forward_and_backward(self) -> None:
        x = torch.randn(4, 1, 28, 28)
        for block_type in ("standard_3x3x2", "single_5x5", "pyra", "pyra_fused"):
            model = build_mnist_model(block_type, base_channels=16)
            logits = model(x)
            self.assertEqual(logits.shape, (4, 10))
            loss = logits.sum()
            loss.backward()


if __name__ == "__main__":
    unittest.main()
