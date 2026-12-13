# KORTEKS Remake

A ground-up PyTorch reconstruction and modernization of the segmentation backbone originally developed for **KORTEKS** (TÜBİTAK 2204-A) — a brain tumor segmentation and VR craniotomy simulation project.

> **Current Milestone:** **Pyra-Block** design, implementation, and 2D viability validation on MNIST.  
> *(This README is updated incrementally as each architectural stage is built and validated.)*

---

## 1. Pyra-Block Architecture

In standard CNN and U-Net architectures, two stacked $3 \times 3$ (or $3 \times 3 \times 3$) convolution layers are typically used in place of a single $5 \times 5$ (or $5 \times 5 \times 5$) convolution layer, matching the $5 \times 5$ effective receptive field while adding an intermediate nonlinearity (Chen et al., 2018).

Rather than choosing one over the other, a **Pyra-Block** runs **both convolutional pathways in parallel** on the same input feature map and concatenates their outputs along the channel axis:

```mermaid
flowchart TD
    X["Input Feature Map (B, C_in, H, W)"]
    B5["Wide Branch: Conv 5×5 (C_in → C_5) → BN → ReLU"]
    B3A["Deep Branch (1/2): Conv 3×3 (C_in → C_3) → BN → ReLU"]
    B3B["Deep Branch (2/2): Conv 3×3 (C_3 → C_3) → BN → ReLU"]
    CAT["Channel Concatenation (dim=1) → (B, C_5 + C_3, H, W)"]
    FUSE["Optional 1×1 Fusion Conv → BN → ReLU"]
    Y["Output Feature Map (B, C_out, H, W)"]

    X --> B5 --> CAT
    X --> B3A --> B3B --> CAT
    CAT --> FUSE --> Y
```

### Design Properties

- **Drop-in Replacement:** Splitting output channels evenly ($C_5 = \lfloor C_{\text{out}} / 2 \rfloor$, $C_3 = C_{\text{out}} - C_5$) guarantees the concatenated output has exact shape $(B, C_{\text{out}}, H, W)$, matching standard double $3 \times 3$ blocks seamlessly.
- **Complementary Receptive Fields:**
  - The **$5 \times 5$ branch** captures broad spatial context in a single linear projection.
  - The **stacked $3 \times 3 \to 3 \times 3$ branch** spans the same $5 \times 5$ effective receptive field with finer local filtering and an extra ReLU nonlinearity.
- **Parameter Efficiency in Encoder Stages:** When an encoder block doubles channel width ($C \to 2C$), splitting output channels across the two branches ($C_5 = C$, $C_3 = C$) reduces weights compared to both standard baselines:

| Block Type ($C \to 2C$ in 2D) | Weight Complexity | Relative to Standard `2× 3×3` |
|---|---|---|
| Standard Double `3×3` (`Conv3×3 → Conv3×3`) | $9(2C^2) + 9(4C^2) = 54C^2$ | `1.00×` (baseline) |
| Single `5×5` (`Conv5×5`) | $25(2C^2) = 50C^2$ | `0.93×` (−7.4%) |
| **Pyra-Block** (`5×5` $\parallel$ `2× 3×3` → Concat) | $25C^2 + 9C^2 + 9C^2 = \mathbf{43C^2}$ | **`0.80×` (−20.4%)** |

Implementation: [`src/korteks/blocks/pyra_block.py`](src/korteks/blocks/pyra_block.py)

---

## 2. MNIST Viability Benchmark

Before scaling Pyra-Blocks to 3D volumetric brain tumor segmentation (**Pyra-Net** and **SP-Net**), we validate gradient flow, convergence stability, and parameter efficiency on **MNIST** (55,000 train / 5,000 val / 10,000 test).

All four models share an identical 3-stage CNN backbone (`1 → 16 → 32 → 64` channels, `MaxPool2d`, `AdaptiveAvgPool2d`, `Dropout(0.25)`, `Linear(64, 10)`), optimizer (`AdamW`, `lr=1e-3`, `weight_decay=1e-4`), cosine LR schedule (6 epochs, `batch_size=256`, `seed=42`, Apple Silicon `mps`), swapping **only** the convolutional block:

| Model | Params | vs. Standard | Best Val Acc | Test Acc | Test Loss | Macro F1 | Train Time | Latency (`B=128`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard CNN (`2× 3×3`) | 72,666 | baseline | 99.36% | 99.45% | 0.0189 | 99.45% | 25.1s | 1.27 ms |
| Ablation CNN (`1× 5×5`) | 65,274 | −10.2% | 98.66% | 98.87% | 0.0395 | 98.86% | 15.1s | 0.98 ms |
| **Pyra-CNN (`5×5 \|\| 2× 3×3`)** | **56,874** | **−21.7%** | 99.24% | **99.28%** | 0.0286 | 99.27% | **18.8s** | 1.39 ms |
| **Pyra-CNN + `1×1` Fusion** | **62,474** | **−14.0%** | 99.26% | **99.30%** | 0.0231 | 99.29% | 25.5s | 1.80 ms |

![MNIST Pyra-Block Viability Benchmark](results/mnist_comparison.png)

### Key Takeaways

1. **Strong Parameter Efficiency:** `Pyra-CNN` reaches **99.28% test accuracy** — within 0.17 percentage points of the standard double `3×3` CNN — while using **21.7% fewer parameters** (`56.9K` vs. `72.7K`) and training **25% faster**.
2. **Parallel Branches Outperform Single `5×5`:** Compared to the single `5×5` ablation (`65.3K` params, `98.87%` test accuracy), `Pyra-CNN` uses **12.9% fewer parameters** yet improves test accuracy by **+0.41 pp** and reduces test cross-entropy loss by **28%** (`0.0286` vs. `0.0395`), confirming the value of pairing the wide `5×5` pathway with the deeper `3×3 → 3×3` pathway.
3. **Cross-Branch Mixing (`1×1` Fusion):** Adding a lightweight `1×1` fusion layer improves calibration (`0.0231` test loss, `99.30%` test accuracy) while still saving **14.0% parameters** relative to the standard baseline.

---

## 3. Repository Structure

```text
korteks-remake/
├── experiments/
│   └── mnist_viability.py      # Reproducible 4-model MNIST benchmark & plotting
├── results/
│   ├── mnist_benchmark.json    # Full epoch-by-epoch metrics and test results
│   └── mnist_comparison.png    # Validation curves and accuracy-vs-params chart
├── src/korteks/
│   ├── blocks/
│   │   └── pyra_block.py       # StandardConvBlock2D, Single5x5ConvBlock2D, PyraBlock2D
│   ├── data/
│   │   └── mnist.py            # Self-contained MD5-verified MNIST downloader & DataLoaders
│   └── models/
│       └── mnist_cnn.py        # Unified 3-stage CNN backbone for fair block comparisons
├── tests/
│   └── test_pyra_block.py      # Shape, channel-split, param-count, and gradient tests
└── requirements.txt
```

---

## 4. Reproducing the Benchmark

```bash
pip install -r requirements.txt

# 1. Run unit tests
python3 -m unittest discover -s tests -v

# 2. Download MNIST into data/mnist/ (also triggered automatically by the benchmark)
python3 src/korteks/data/mnist.py

# 3. Run the 4-model MNIST viability benchmark
python3 experiments/mnist_viability.py --epochs 6 --batch-size 256 --base-channels 16 --seed 42
```

---

## References

- Chen, W., Liu, B., Peng, S., Sun, J., & Qiao, X. (2018). *S3D-UNet: Separable 3D U-Net for Brain Tumor Segmentation.* International MICCAI Brainlesion Workshop (BrainLes 2018), LNCS 11384, pp. 358–368.
