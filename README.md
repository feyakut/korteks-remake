# KORTEKS Remake

PyTorch reconstruction of the 3D brain tumor segmentation architecture originally developed for the project **KORTEKS** (TÜBİTAK 2204-A) that was developed by me in 2023.

## Pyra-Block

Standard CNN/U-Net blocks replace a `5×5` convolution with two stacked `3×3` convolutions. A **Pyra-Block** runs both in parallel on the same input (splitting output channels evenly) and concatenates the outputs along the channel dimension — combining wide single-step context with deeper local nonlinearity while using ~20% fewer parameters in channel-doubling stages (`src/korteks/blocks/pyra_block.py`).

### MNIST Viability Check

Quick 2D sanity check before 3D segmentation (identical 3-stage CNN backbone, 6 epochs, `base_channels=16`, MPS):

| Model | Params | Test Acc | Test Loss |
|---|---:|---:|---:|
| Standard CNN (`2× 3×3`) | 72,666 | 99.45% | 0.0189 |
| Ablation CNN (`1× 5×5`) | 65,274 | 98.87% | 0.0395 |
| **Pyra-CNN (`5×5 \|\| 2× 3×3`)** | **56,874** | **99.28%** | 0.0286 |
| **Pyra-CNN + `1×1` Fusion** | **62,474** | **99.30%** | 0.0231 |

Pyra-CNN matches the double-`3×3` baseline within 0.17 pp using **21.7% fewer parameters**, and outperforms the single-`5×5` ablation (+0.41 pp) with fewer parameters. Full curves and reproduction notes are in [docs/mnist_viability.md](docs/mnist_viability.md).

## S3D-UNet (Testing Baseline)

> *Note: `S3D-UNet` (Chen et al., 2018) was recreated here strictly for testing and head-to-head benchmarking against SP-Net.*

5-level 3D U-Net using multi-view separable 3D residual blocks (axial, sagittal, and coronal 2D+1D convolutions) in [`src/korteks/blocks/s3d_block.py`](src/korteks/blocks/s3d_block.py) and [`src/korteks/models/s3d_unet.py`](src/korteks/models/s3d_unet.py) (`3.71M` params at `[16, 32, 64, 128, 256]`).

## SP-Net (Separable Pyra-Net)

Our core 3D segmentation model combining S3D-UNet's multi-view separable convolutions with **Pyra-Blocks** (`SeparablePyraBlock3D`: full-width double `S3D-3×3×3` $\parallel$ multi-view separable `5×5×5` concatenated with 3D Squeeze-and-Excitation channel fusion) plus lightweight entry/exit `S3D-3×3×3` optimization blocks at full resolution for lower-resource hardware ([`src/korteks/blocks/sp_block.py`](src/korteks/blocks/sp_block.py), [`src/korteks/models/sp_net.py`](src/korteks/models/sp_net.py)).

Training & benchmarking notebook for MSD `Task01_BrainTumour`: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feyakut/korteks-remake/blob/main/notebooks/train_colab.ipynb)



