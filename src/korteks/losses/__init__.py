"""Loss functions for 3D brain tumor segmentation."""

from .segmentation import DeepSupervisionLoss, DiceCELoss

__all__ = ["DiceCELoss", "DeepSupervisionLoss"]
