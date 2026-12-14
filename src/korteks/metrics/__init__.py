"""Evaluation metrics and sliding-window inference for 3D brain tumor segmentation."""

from .brats import compute_brats_dice, sliding_window_inference_3d

__all__ = ["compute_brats_dice", "sliding_window_inference_3d"]
