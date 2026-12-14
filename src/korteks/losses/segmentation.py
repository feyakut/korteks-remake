"""Multi-class Soft Dice + Cross-Entropy loss with deep supervision support."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceCELoss(nn.Module):
    """Combined multi-class Cross-Entropy + Foreground Soft Dice loss.

    Computes all reductions in float32 for numerical stability under AMP
    (fp16/bf16) training.
    """

    def __init__(
        self,
        num_classes: int = 4,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        include_background: bool = False,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.include_background = include_background
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f32 = logits.float()
        targets_long = targets.long()

        ce_loss = F.cross_entropy(logits_f32, targets_long)

        probs = F.softmax(logits_f32, dim=1)
        one_hot = F.one_hot(targets_long, num_classes=self.num_classes)
        # (B, D, H, W, C) -> (B, C, D, H, W)
        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()

        start_cls = 0 if self.include_background else 1
        probs_fg = probs[:, start_cls:]
        target_fg = one_hot[:, start_cls:]

        reduce_dims = (0, 2, 3, 4)
        intersection = torch.sum(probs_fg * target_fg, dim=reduce_dims)
        denom = torch.sum(probs_fg, dim=reduce_dims) + torch.sum(target_fg, dim=reduce_dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_per_class.mean()

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class DeepSupervisionLoss(nn.Module):
    """Wraps a base segmentation loss to handle auxiliary deep-supervision outputs."""

    def __init__(self, base_loss: nn.Module) -> None:
        super().__init__()
        self.base_loss = base_loss

    def forward(
        self,
        outputs: Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return self.base_loss(outputs, targets)

        main_logits, aux_list = outputs
        if not aux_list:
            return self.base_loss(main_logits, targets)

        # Ordered from finest (main) to coarsest aux head; aux_list from decoder is coarse -> fine
        ordered_heads = [main_logits] + list(reversed(aux_list))
        raw_weights = [0.5**i for i in range(len(ordered_heads))]
        weight_sum = sum(raw_weights)
        weights = [w / weight_sum for w in raw_weights]

        total_loss = weights[0] * self.base_loss(main_logits, targets)
        targets_float = targets.unsqueeze(1).float()
        for weight, aux_logits in zip(weights[1:], ordered_heads[1:]):
            ds_targets = (
                F.interpolate(targets_float, size=aux_logits.shape[2:], mode="nearest")
                .squeeze(1)
                .long()
            )
            total_loss = total_loss + weight * self.base_loss(aux_logits, ds_targets)
        return total_loss
