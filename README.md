# KORTEKS Remake

PyTorch reconstruction of the 3D brain tumor segmentation architecture originally developed for the project **KORTEKS** (TÜBİTAK 2204-A) that was developed by me, [@ferhatgg](https://github.com/ferhatGGGG), and [@furkanmm](https://github.com/furkanmm) in 2023.
The original Turkish report can be read [here](korteks_ai_part_turkish.pdf).

## Pyra-Block

Most CNN and U-Net designs swap out `5×5` convolutions for two stacked `3×3` layers to get the same receptive field with extra nonlinearity. A **Pyra-Block** runs both paths side by side on the same input and concatenates their outputs, letting the network pull wide context and finer local detail at the same time (`src/korteks/blocks/pyra_block.py`).

### MNIST Viability Check

Before scaling up to 3D MRI volumes, I ran a quick 2D check on MNIST using the same 3-stage CNN backbone for all models (6 epochs, `base_channels=16`, Apple MPS):

| Model | Params | Test Acc | Test Loss |
|---|---:|---:|---:|
| Standard CNN (`2× 3×3`) | 72,666 | 99.45% | 0.0189 |
| Ablation CNN (`1× 5×5`) | 65,274 | 98.87% | 0.0395 |
| **Pyra-CNN (`5×5 \|\| 2× 3×3`)** | **56,874** | **99.28%** | 0.0286 |
| **Pyra-CNN + `1×1` Fusion** | **62,474** | **99.30%** | 0.0231 |

Pyra-CNN stays within 0.17 pp of the standard double-`3×3` baseline while using **21.7% fewer parameters**, and beats the single-`5×5` ablation (+0.41 pp) with fewer weights. Full curves are in [docs/mnist_viability.md](docs/mnist_viability.md).

## SP-Net (Separable Pyra-Net) & S3D-UNet

- **SP-Net** ([`sp_block.py`](src/korteks/blocks/sp_block.py), [`sp_net.py`](src/korteks/models/sp_net.py)): Brings the Pyra-Block idea into 3D brain MRI segmentation by building it on top of S3D-UNet's separable 3D convolutions. Each deep stage runs a full double `3×3×3` separable path alongside a wider `5×5×5` path (split across axial, sagittal, and coronal planes), then blends the two with a lightweight channel-attention gate so the model can lean on wider context for diffuse edema and finer detail for sharp tumor rims. The first and last full-resolution stages use simpler single `3×3×3` blocks to keep memory usage down.
- **S3D-UNet** ([`s3d_block.py`](src/korteks/blocks/s3d_block.py), [`s3d_unet.py`](src/korteks/models/s3d_unet.py)): Recreated from Chen et al. (2018) for testing and benchmarking against SP-Net.

### 3D Brain Tumor Segmentation Results (MSD Task01_BrainTumour)

Both models were trained and evaluated under the same setup on the 97-volume validation split (`387 train / 97 val`, 4 MRI modalities, `128³` patches, 60 epochs, deep supervision, `0.5`-overlap sliding-window inference):

| Model | Params | Mean Dice | Whole Tumor (WT) | Tumor Core (TC) | Enhancing Tumor (ET) |
|---|---:|---:|---:|---:|---:|
| S3D-UNet (Baseline) | 3.71M | 81.78% | 88.72% | 81.55% | 75.06% |
| **SP-Net (Separable Pyra-Net)** | **4.33M** | **82.41%** | **89.06%** | **81.91%** | **76.27%** |
| **Delta (SP-Net vs. S3D-UNet)** | +16.6% | **+0.63 pp** | **+0.34 pp** | **+0.36 pp** | **+1.21 pp** |

SP-Net outperformed S3D-UNet across all three tumor regions — with the largest gain on Enhancing Tumor (+1.21 pp) — though this improvement comes with a tradeoff of using ~16.6% more parameters (`4.33M` vs. `3.71M`).

![S3D-UNet vs SP-Net Validation Curves](results/brats_comparison.png)

![Qualitative 3D MRI Axial Slice Comparison](results/brats_slices.jpg)
