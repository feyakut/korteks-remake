"""Unit tests for SeparablePyraBlock3D and SP-Net."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from korteks.blocks import SeparablePyraBlock3D
from korteks.models import SPNet, build_sp_net


class TestSPNet(unittest.TestCase):
    def test_sp_block_shapes_and_gradients(self) -> None:
        x = torch.randn(1, 32, 16, 16, 16, requires_grad=True)
        block = SeparablePyraBlock3D(32, 32)
        out = block(x)
        self.assertEqual(out.shape, (1, 32, 16, 16, 16))
        out.mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(block.residual_scale.grad)

    def test_sp_block_channel_projection(self) -> None:
        x = torch.randn(1, 16, 12, 12, 12)
        block = SeparablePyraBlock3D(16, 32)
        self.assertEqual(block(x).shape, (1, 32, 12, 12, 12))

    def test_sp_net_forward_and_backward(self) -> None:
        model = build_sp_net(in_channels=4, num_classes=4, base_channels=16, num_levels=5)
        x = torch.randn(1, 4, 32, 32, 32)
        logits = model(x)
        self.assertEqual(logits.shape, (1, 4, 32, 32, 32))
        logits.mean().backward()

    def test_sp_net_deep_supervision(self) -> None:
        model = SPNet(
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

        model.eval()
        eval_out = model(x)
        self.assertIsInstance(eval_out, torch.Tensor)
        self.assertEqual(eval_out.shape, (1, 4, 16, 16, 16))


if __name__ == "__main__":
    unittest.main()
