"""BraTS / MSD composite region Dice metrics and 3D sliding-window inference.

Computes the three standard clinical glioma segmentation metrics:
  - **WT** (Whole Tumor):     Edema + Non-Enhancing + Enhancing
  - **TC** (Tumor Core):      Non-Enhancing + Enhancing
  - **ET** (Enhancing Tumor): Enhancing

Supports both MSD Task01_BrainTumour labels (1=ED, 2=NCR/NET, 3=ET) and
standard BraTS 2018-2021 labels (1=NCR/NET, 2=ED, 4=ET).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LabelScheme = Literal["msd", "brats"]


def _binary_dice(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_sum = int(pred.sum().item())
    target_sum = int(target.sum().item())
    if pred_sum == 0 and target_sum == 0:
        return 1.0
    if pred_sum == 0 or target_sum == 0:
        return 0.0
    inter = int((pred & target).sum().item())
    return (2.0 * inter) / (pred_sum + target_sum)


def compute_brats_dice(
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
    label_scheme: LabelScheme = "msd",
) -> Dict[str, float]:
    """Compute WT, TC, ET, and Mean Dice on a single 3D prediction & label mask."""
    if label_scheme == "msd":
        pred_wt, targ_wt = pred_labels >= 1, target_labels >= 1
        pred_tc, targ_tc = pred_labels >= 2, target_labels >= 2
        pred_et, targ_et = pred_labels == 3, target_labels == 3
    elif label_scheme == "brats":
        pred_wt, targ_wt = pred_labels > 0, target_labels > 0
        pred_tc = (pred_labels == 1) | (pred_labels == 4)
        targ_tc = (target_labels == 1) | (target_labels == 4)
        pred_et, targ_et = pred_labels == 4, target_labels == 4
    else:
        raise ValueError(f"Unknown label_scheme: {label_scheme!r}")

    wt = _binary_dice(pred_wt, targ_wt)
    tc = _binary_dice(pred_tc, targ_tc)
    et = _binary_dice(pred_et, targ_et)
    return {
        "dice_wt": wt,
        "dice_tc": tc,
        "dice_et": et,
        "dice_mean": (wt + tc + et) / 3.0,
    }


def _gaussian_importance_map(
    patch_size: Tuple[int, int, int],
    sigma_scale: float = 0.125,
    device: torch.device | None = None,
) -> torch.Tensor:
    """3D Gaussian weighting window to blend overlapping sliding-window patches."""
    axes = []
    for size in patch_size:
        coords = np.linspace(-0.5, 0.5, size, dtype=np.float32)
        gauss = np.exp(-(coords**2) / (2.0 * (sigma_scale**2)))
        axes.append(gauss)
    window = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    window = np.maximum(window / window.max(), 1e-3).astype(np.float32)
    return torch.from_numpy(window).to(device=device)


def _compute_steps(vol_len: int, patch_len: int, overlap: float) -> List[int]:
    if vol_len <= patch_len:
        return [0]
    stride = max(1, int(round(patch_len * (1.0 - overlap))))
    starts = list(range(0, vol_len - patch_len + 1, stride))
    if starts[-1] != vol_len - patch_len:
        starts.append(vol_len - patch_len)
    return starts


@torch.no_grad()
def sliding_window_inference_3d(
    model: nn.Module,
    volume: torch.Tensor,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.5,
    num_classes: int = 4,
    sw_batch_size: int = 2,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run Gaussian-weighted 3D sliding-window inference on ``volume (1, C, D, H, W)``.

    Returns full-volume logits of shape ``(1, num_classes, D, H, W)``.
    """
    model.eval()
    device = volume.device
    _, _, orig_d, orig_h, orig_w = volume.shape
    pd, ph, pw = patch_size

    # Pad volume if smaller than patch_size along any axis
    pad_d = max(0, pd - orig_d)
    pad_h = max(0, ph - orig_h)
    pad_w = max(0, pw - orig_w)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        volume = F.pad(volume, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)

    _, _, d, h, w = volume.shape
    d_starts = _compute_steps(d, pd, overlap)
    h_starts = _compute_steps(h, ph, overlap)
    w_starts = _compute_steps(w, pw, overlap)

    coords = [(ds, hs, ws) for ds in d_starts for hs in h_starts for ws in w_starts]
    importance = _gaussian_importance_map(patch_size, device=device)

    output_sum = torch.zeros((1, num_classes, d, h, w), dtype=torch.float32, device=device)
    weight_sum = torch.zeros((1, 1, d, h, w), dtype=torch.float32, device=device)

    use_amp = amp_dtype is not None and device.type == "cuda"
    for i in range(0, len(coords), sw_batch_size):
        batch_coords = coords[i : i + sw_batch_size]
        patches = torch.cat(
            [
                volume[:, :, ds : ds + pd, hs : hs + ph, ws : ws + pw]
                for ds, hs, ws in batch_coords
            ],
            dim=0,
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            preds = model(patches)
            if isinstance(preds, tuple):
                preds = preds[0]
        preds = preds.float()

        for b_idx, (ds, hs, ws) in enumerate(batch_coords):
            output_sum[:, :, ds : ds + pd, hs : hs + ph, ws : ws + pw] += (
                preds[b_idx : b_idx + 1] * importance
            )
            weight_sum[:, :, ds : ds + pd, hs : hs + ph, ws : ws + pw] += importance

    logits = output_sum / torch.clamp(weight_sum, min=1e-6)
    return logits[:, :, :orig_d, :orig_h, :orig_w]
