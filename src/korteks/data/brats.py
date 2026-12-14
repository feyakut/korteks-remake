"""3D MRI dataset utilities for MSD Task01_BrainTumour (BraTS subset).

Supports:
  1. Direct loading from unpacked ``Task01_BrainTumour`` NIfTI directories
     (``imagesTr/*.nii.gz`` and ``labelsTr/*.nii.gz``).
  2. One-time preprocessing into a fast local SSD ``.npy`` cache (tight brain
     bounding-box crop + per-modality brain-mask z-score normalization stored
     as float16 images and uint8 labels), eliminating gzip decompression
     bottlenecks during GPU training on Colab Pro (L4 / A100).

MSD Task01_BrainTumour label mapping:
  - 0: Background
  - 1: Peritumoral Edema (ED)
  - 2: Non-Enhancing Tumor / Necrotic Core (NCR/NET)
  - 3: GD-Enhancing Tumor (ET)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

MSD_TASK01_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"


def discover_msd_cases(root_dir: str | Path) -> List[Dict[str, str]]:
    """Return sorted list of ``{"id", "image", "label"}`` dicts from MSD Task01."""
    root = Path(root_dir)
    images_dir = root / "imagesTr"
    labels_dir = root / "labelsTr"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'imagesTr/' and 'labelsTr/' inside {root.resolve()}"
        )

    cases: List[Dict[str, str]] = []
    for img_path in sorted(images_dir.glob("*.nii*")):
        # Skip macOS AppleDouble metadata files bundled inside MSD tarballs
        if img_path.name.startswith("._"):
            continue
        lbl_path = labels_dir / img_path.name
        if not lbl_path.exists():
            continue
        case_id = img_path.name.replace(".nii.gz", "").replace(".nii", "")
        cases.append(
            {
                "id": case_id,
                "image": str(img_path),
                "label": str(lbl_path),
            }
        )

    if not cases:
        raise RuntimeError(f"No valid NIfTI image/label pairs found in {root.resolve()}")
    return cases


def _crop_to_brain_bbox(
    image: np.ndarray,
    label: np.ndarray,
    margin: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop ``image (4, D, H, W)`` and ``label (D, H, W)`` to non-zero brain mask."""
    brain_mask = np.any(image > 0, axis=0) | (label > 0)
    coords = np.argwhere(brain_mask)
    if coords.size == 0:
        return image, label

    mins = np.maximum(coords.min(axis=0) - margin, 0)
    maxs = np.minimum(coords.max(axis=0) + margin + 1, label.shape)
    d0, h0, w0 = mins.tolist()
    d1, h1, w1 = maxs.tolist()
    return image[:, d0:d1, h0:h1, w0:w1], label[d0:d1, h0:h1, w0:w1]


def _normalize_modalities(image: np.ndarray) -> np.ndarray:
    """Per-modality z-score normalization over non-zero brain voxels."""
    out = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[0]):
        vol = image[c].astype(np.float32, copy=False)
        mask = vol > 0
        if np.any(mask):
            vals = vol[mask]
            mean = float(vals.mean())
            std = float(vals.std())
            if std > 1e-6:
                out[c, mask] = (vals - mean) / std
            else:
                out[c, mask] = vals - mean
    return out


def load_nifti_case(image_path: str | Path, label_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load an MSD 4D NIfTI volume and 3D label mask as ``(4, D, H, W)`` & ``(D, H, W)``."""
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "nibabel is required to load NIfTI MRI volumes. Install it with: pip install nibabel"
        ) from exc

    img_raw = np.asarray(nib.load(str(image_path)).dataobj, dtype=np.float32)
    lbl_raw = np.asarray(nib.load(str(label_path)).dataobj, dtype=np.uint8)

    # MSD Task01 images have shape (H, W, D, 4) -> transpose to (4, D, H, W)
    if img_raw.ndim != 4 or img_raw.shape[-1] != 4:
        raise ValueError(f"Expected 4D MSD MRI with shape (H, W, D, 4), got {img_raw.shape}")
    image = np.transpose(img_raw, (3, 2, 0, 1))
    label = np.transpose(lbl_raw, (2, 0, 1))

    image, label = _crop_to_brain_bbox(image, label, margin=4)
    image = _normalize_modalities(image)
    return image, label


def _cache_single_case(args: Tuple[Dict[str, str], str]) -> Dict[str, str]:
    case, out_dir_str = args
    out_dir = Path(out_dir_str)
    cid = case["id"]
    img_out = out_dir / f"{cid}_img.npy"
    lbl_out = out_dir / f"{cid}_lbl.npy"

    if not (img_out.exists() and lbl_out.exists()):
        image, label = load_nifti_case(case["image"], case["label"])
        np.save(img_out, image.astype(np.float16))
        np.save(lbl_out, label.astype(np.uint8))

    return {
        "id": cid,
        "image": str(img_out),
        "label": str(lbl_out),
    }


def preprocess_msd_to_cache(
    msd_dir: str | Path,
    cache_dir: str | Path,
    max_cases: int | None = None,
    num_workers: int | None = None,
) -> Path:
    """Preprocess MSD Task01 NIfTI files into a fast local ``.npy`` cache.

    Saves each case as ``<id>_img.npy`` (float16) and ``<id>_lbl.npy`` (uint8),
    plus ``manifest.json``. Uses parallel worker processes across CPU cores to
    accelerate gzip NIfTI decompression.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm

    cases = discover_msd_cases(msd_dir)
    if max_cases is not None:
        cases = cases[:max_cases]

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    workers = num_workers if num_workers is not None else max(1, min(8, (os.cpu_count() or 2)))
    tasks = [(case, str(out_dir)) for case in cases]

    if workers <= 1 or len(tasks) <= 4:
        manifest = [
            _cache_single_case(t)
            for t in tqdm(tasks, desc="Caching MSD Task01 to SSD")
        ]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            manifest = list(
                tqdm(
                    pool.map(_cache_single_case, tasks),
                    total=len(tasks),
                    desc=f"Caching MSD Task01 to SSD ({workers} workers)",
                )
            )

    manifest.sort(key=lambda item: item["id"])
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def split_cases(
    cases: Sequence[Dict[str, str]],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Deterministic patient-level train/val split."""
    indices = list(range(len(cases)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(len(cases) * val_fraction)))
    val_idx = set(indices[:val_count])
    train_cases = [cases[i] for i in range(len(cases)) if i not in val_idx]
    val_cases = [cases[i] for i in range(len(cases)) if i in val_idx]
    return train_cases, val_cases


def _pad_if_needed(
    image: np.ndarray,
    label: np.ndarray,
    patch_size: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    _, d, h, w = image.shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - d)
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    if pad_d == 0 and pad_h == 0 and pad_w == 0:
        return image, label

    pad_spec_lbl = (
        (pad_d // 2, pad_d - pad_d // 2),
        (pad_h // 2, pad_h - pad_h // 2),
        (pad_w // 2, pad_w - pad_w // 2),
    )
    pad_spec_img = ((0, 0),) + pad_spec_lbl
    image = np.pad(image, pad_spec_img, mode="constant", constant_values=0.0)
    label = np.pad(label, pad_spec_lbl, mode="constant", constant_values=0)
    return image, label


def _sample_patch(
    image: np.ndarray,
    label: np.ndarray,
    patch_size: Tuple[int, int, int],
    fg_prob: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    image, label = _pad_if_needed(image, label, patch_size)
    _, d, h, w = image.shape
    pd, ph, pw = patch_size

    use_fg = rng.random() < fg_prob
    center: Tuple[int, int, int] | None = None
    if use_fg:
        # Favor rare tumor subregions (ET=3, TC=2) equally with edema (1)
        present_classes = [c for c in (1, 2, 3) if np.any(label == c)]
        if present_classes:
            chosen_class = int(rng.choice(present_classes))
            fg_coords = np.argwhere(label == chosen_class)
            pt = fg_coords[int(rng.integers(0, len(fg_coords)))]
            # Add small jitter so the tumor isn't always dead-center
            jitter = rng.integers(-16, 17, size=3)
            center = (int(pt[0] + jitter[0]), int(pt[1] + jitter[1]), int(pt[2] + jitter[2]))

    if center is not None:
        d0 = int(np.clip(center[0] - pd // 2, 0, d - pd))
        h0 = int(np.clip(center[1] - ph // 2, 0, h - ph))
        w0 = int(np.clip(center[2] - pw // 2, 0, w - pw))
    else:
        d0 = int(rng.integers(0, d - pd + 1))
        h0 = int(rng.integers(0, h - ph + 1))
        w0 = int(rng.integers(0, w - pw + 1))

    img_patch = image[:, d0 : d0 + pd, h0 : h0 + ph, w0 : w0 + pw]
    lbl_patch = label[d0 : d0 + pd, h0 : h0 + ph, w0 : w0 + pw]
    return img_patch.copy(), lbl_patch.copy()


def _augment_patch(
    image: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    # Random 3D axis flips
    for axis in (1, 2, 3):
        if rng.random() < 0.5:
            image = np.flip(image, axis=axis)
            label = np.flip(label, axis=axis - 1)

    image = np.ascontiguousarray(image, dtype=np.float32)
    label = np.ascontiguousarray(label, dtype=np.int64)

    # Random per-modality intensity scale & shift over non-zero brain voxels
    brain = image != 0.0
    if rng.random() < 0.5:
        scale = rng.uniform(0.9, 1.1, size=(image.shape[0], 1, 1, 1)).astype(np.float32)
        shift = rng.uniform(-0.1, 0.1, size=(image.shape[0], 1, 1, 1)).astype(np.float32)
        image = np.where(brain, image * scale + shift, 0.0)

    # Light Gaussian noise
    if rng.random() < 0.2:
        noise = rng.normal(0.0, 0.05, size=image.shape).astype(np.float32)
        image = np.where(brain, image + noise, 0.0)

    return image, label


class MSDBrainTumourDataset(Dataset):
    """PyTorch Dataset for MSD Task01_BrainTumour (raw NIfTI or cached ``.npy``)."""

    def __init__(
        self,
        cases: Sequence[Dict[str, str]],
        patch_size: Tuple[int, int, int] = (128, 128, 128),
        train: bool = True,
        fg_prob: float = 0.67,
        cached: bool = True,
        seed: int = 42,
    ) -> None:
        self.cases = list(cases)
        self.patch_size = patch_size
        self.train = train
        self.fg_prob = fg_prob
        self.cached = cached
        self.seed = seed

    def __len__(self) -> int:
        return len(self.cases)

    def _load(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        case = self.cases[idx]
        if self.cached:
            image = np.load(case["image"]).astype(np.float32)
            label = np.load(case["label"]).astype(np.uint8)
            return image, label
        return load_nifti_case(case["image"], case["label"])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, label = self._load(idx)
        if self.train:
            rng = np.random.default_rng()
            image, label = _sample_patch(image, label, self.patch_size, self.fg_prob, rng)
            image, label = _augment_patch(image, label, rng)
        else:
            image = np.ascontiguousarray(image, dtype=np.float32)
            label = np.ascontiguousarray(label, dtype=np.int64)

        return torch.from_numpy(image), torch.from_numpy(label)
