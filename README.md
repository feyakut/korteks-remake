# KORTEKS Remake

PyTorch reconstruction of the 3D brain tumor segmentation architecture originally developed for **KORTEKS** (TÜBİTAK 2204-A).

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
