# KORTEKS Remake

PyTorch reconstruction of the 3D brain tumor segmentation architecture originally developed for the project **KORTEKS** (TÜBİTAK 2204-A) that was developed by me in 2023.

## Pyra-Block

Standard CNN/U-Net blocks replace a `5×5` convolution with two stacked `3×3` convolutions. A **Pyra-Block** runs both pathways in parallel and concatenates their outputs along the channel dimension — pairing wide single-step spatial context with deeper local nonlinearity (`src/korteks/blocks/pyra_block.py`).

### MNIST Viability Check

Initial 2D sanity check (identical 3-stage CNN backbone, 6 epochs, `base_channels=16`, MPS):

| Model | Params | Test Acc | Test Loss |
|---|---:|---:|---:|
| Standard CNN (`2× 3×3`) | 72,666 | 99.45% | 0.0189 |
| Ablation CNN (`1× 5×5`) | 65,274 | 98.87% | 0.0395 |
| **Pyra-CNN (`5×5 \|\| 2× 3×3`)** | **56,874** | **99.28%** | 0.0286 |
| **Pyra-CNN + `1×1` Fusion** | **62,474** | **99.30%** | 0.0231 |

Pyra-CNN matches the double-`3×3` baseline within 0.17 pp using **21.7% fewer parameters**, and outperforms the single-`5×5` ablation (+0.41 pp). Full curves are in [docs/mnist_viability.md](docs/mnist_viability.md).

## SP-Net (Separable Pyra-Net) & S3D-UNet Baseline

- **SP-Net** ([`sp_block.py`](src/korteks/blocks/sp_block.py), [`sp_net.py`](src/korteks/models/sp_net.py)): 5-level 3D U-Net (`[16, 32, 64, 128, 256]`) replacing standard 3D convolutions with **Separable Pyra-Blocks** — a full-width double `S3D-3×3×3` branch in parallel with a multi-view axial/sagittal/coronal separable `5×5×5` branch, fused via 3D Squeeze-and-Excitation channel gating and a residual refinement connection. Lightweight `S3D-3×3×3` entry/exit blocks are used at full resolution for lower memory overhead.
- **S3D-UNet** ([`s3d_block.py`](src/korteks/blocks/s3d_block.py), [`s3d_unet.py`](src/korteks/models/s3d_unet.py)): *Recreated strictly for testing and head-to-head benchmarking against SP-Net* (Chen et al., 2018).

### 3D Brain Tumor Segmentation Results (MSD Task01_BrainTumour)

Evaluated on the 97-volume validation split (`387 train / 97 val`, 4 MRI modalities, `128³` patches, 60 epochs, deep supervision, `0.5`-overlap Gaussian sliding-window inference):

| Model | Params | Mean Dice | Whole Tumor (WT) | Tumor Core (TC) | Enhancing Tumor (ET) |
|---|---:|---:|---:|---:|---:|
| S3D-UNet (Baseline) | 3.71M | 81.78% | 88.72% | 81.55% | 75.06% |
| **SP-Net (Separable Pyra-Net)** | **4.33M** | **82.41%** | **89.06%** | **81.91%** | **76.27%** |
| **Delta (SP-Net vs. S3D-UNet)** | +16.6% | **+0.63 pp** | **+0.34 pp** | **+0.36 pp** | **+1.21 pp** |

![S3D-UNet vs SP-Net Validation Curves](results/brats_comparison.png)

![Qualitative 3D MRI Axial Slice Comparison](results/brats_slices.jpg)
