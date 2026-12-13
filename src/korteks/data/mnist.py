"""MNIST dataset downloader and PyTorch Dataset/DataLoader utilities.

Downloads the standard MNIST IDX gzip archives into a local ``data/mnist``
directory without requiring ``torchvision``, verifies MD5 checksums, and
exposes standard PyTorch ``Dataset`` and ``DataLoader`` objects.
"""

from __future__ import annotations

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]

MNIST_FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def _md5(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_mnist(data_dir: str | Path = "data") -> Path:
    """Download and verify MNIST IDX files into ``<data_dir>/mnist``.

    Returns the path to the ``mnist`` directory containing the four ``.gz`` files.
    """
    mnist_dir = Path(data_dir) / "mnist"
    mnist_dir.mkdir(parents=True, exist_ok=True)

    for key, (filename, expected_md5) in MNIST_FILES.items():
        dest = mnist_dir / filename
        if dest.exists() and _md5(dest) == expected_md5:
            continue

        last_err: Exception | None = None
        for base_url in MNIST_MIRRORS:
            url = base_url + filename
            try:
                print(f"Downloading {filename} from {base_url}...")
                urllib.request.urlretrieve(url, dest)
                actual_md5 = _md5(dest)
                if actual_md5 != expected_md5:
                    raise ValueError(
                        f"MD5 mismatch for {filename}: expected {expected_md5}, got {actual_md5}"
                    )
                last_err = None
                break
            except Exception as exc:  # pragma: no cover - network fallback
                last_err = exc
                if dest.exists():
                    dest.unlink()

        if last_err is not None:
            raise RuntimeError(f"Failed to download {filename} ({key})") from last_err

    return mnist_dir


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid MNIST image file magic number: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(num_images, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid MNIST label file magic number: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(num_labels)


class MNISTDataset(Dataset):
    """PyTorch Dataset for MNIST stored in IDX gzip format."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        train: bool = True,
        download: bool = True,
        normalize: bool = True,
    ) -> None:
        mnist_dir = download_mnist(data_dir) if download else Path(data_dir) / "mnist"
        img_key = "train_images" if train else "test_images"
        lbl_key = "train_labels" if train else "test_labels"

        images = _read_idx_images(mnist_dir / MNIST_FILES[img_key][0])
        labels = _read_idx_labels(mnist_dir / MNIST_FILES[lbl_key][0])

        # Convert to float32 tensor of shape (N, 1, 28, 28) in [0, 1]
        tensor_images = torch.from_numpy(images.copy()).float().unsqueeze(1) / 255.0
        if normalize:
            tensor_images = (tensor_images - MNIST_MEAN) / MNIST_STD

        self.images = tensor_images
        self.labels = torch.from_numpy(labels.copy()).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


def get_mnist_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    val_split: int = 5000,
    seed: int = 42,
    download: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return ``(train_loader, val_loader, test_loader)`` for MNIST."""
    full_train = MNISTDataset(data_dir=data_dir, train=True, download=download)
    test_ds = MNISTDataset(data_dir=data_dir, train=False, download=download)

    num_train = len(full_train)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(num_train, generator=generator).tolist()
    val_indices = indices[:val_split]
    train_indices = indices[val_split:]

    train_ds = Subset(full_train, train_indices)
    val_ds = Subset(full_train, val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    out_dir = download_mnist("data")
    print(f"MNIST dataset ready in: {out_dir.resolve()}")
