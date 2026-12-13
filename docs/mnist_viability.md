# MNIST Pyra-Block Viability Benchmark

Detailed notes, full metrics, and reproduction instructions for the 2D Pyra-Block sanity check on MNIST.

## Architecture Comparison

All four models share an identical 3-stage CNN backbone (`1 → 16 → 32 → 64`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Dropout(0.25)`, `Linear(64, 10)`), trained with `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `CosineAnnealingLR`, `batch_size=256`, `epochs=6`, `seed=42` on Apple Silicon `mps` (55,000 train / 5,000 val / 10,000 test).

| Model | Params | vs. Standard | Best Val Acc | Test Acc | Test Loss | Macro F1 | Train Time | Latency (`B=128`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard CNN (`2× 3×3`) | 72,666 | baseline | 99.36% | 99.45% | 0.0189 | 99.45% | 25.1s | 1.27 ms |
| Ablation CNN (`1× 5×5`) | 65,274 | −10.2% | 98.66% | 98.87% | 0.0395 | 98.86% | 15.1s | 0.98 ms |
| **Pyra-CNN (`5×5 \|\| 2× 3×3`)** | **56,874** | **−21.7%** | 99.24% | **99.28%** | 0.0286 | 99.27% | **18.8s** | 1.39 ms |
| **Pyra-CNN + `1×1` Fusion** | **62,474** | **−14.0%** | 99.26% | **99.30%** | 0.0231 | 99.29% | 25.5s | 1.80 ms |

![MNIST Pyra-Block Viability Benchmark](../results/mnist_comparison.png)

## Reproduction

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 experiments/mnist_viability.py --epochs 6 --batch-size 256 --base-channels 16 --seed 42
```

Raw per-epoch metrics are saved in [`results/mnist_benchmark.json`](../results/mnist_benchmark.json).
