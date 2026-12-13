"""MNIST viability benchmark: Standard CNN Blocks vs. Pyra-Blocks.

Trains identical 3-stage CNN backbones on MNIST, swapping only the
convolutional block:
  1. standard_3x3x2 : Classic U-Net / VGG double 3x3 block
  2. single_5x5     : Single 5x5 convolution ablation
  3. pyra           : Pyra-Block (5x5 || double 3x3 -> Concat)
  4. pyra_fused     : Pyra-Block with 1x1 cross-branch fusion

Saves structured JSON metrics to ``results/mnist_benchmark.json`` and a
publication-ready comparison plot to ``results/mnist_comparison.png``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure matplotlib uses a writable cache dir in restricted environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-korteks")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

# Allow running directly as `python3 experiments/mnist_viability.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from korteks.data.mnist import get_mnist_dataloaders
from korteks.models.mnist_cnn import BlockType, build_mnist_model


MODEL_SPECS: List[Tuple[BlockType, str, str]] = [
    ("standard_3x3x2", "Standard CNN (2x 3x3)", "#4C78A8"),
    ("single_5x5", "Ablation CNN (1x 5x5)", "#9ECAE9"),
    ("pyra", "Pyra-CNN (5x5 || 2x 3x3)", "#E45756"),
    ("pyra_fused", "Pyra-CNN + 1x1 Fusion", "#F58518"),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


@torch.no_grad()
def measure_inference_latency_ms(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 128,
    warmup: int = 5,
    runs: int = 30,
) -> float:
    model.eval()
    dummy = torch.randn(batch_size, 1, 28, 28, device=device)
    for _ in range(warmup):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = (time.perf_counter() - start) / runs
    return elapsed * 1000.0


def train_and_evaluate(
    block_type: BlockType,
    display_name: str,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    base_channels: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    model = build_mnist_model(block_type=block_type, base_channels=base_channels).to(device)
    n_params = count_parameters(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_state: Dict[str, torch.Tensor] | None = None

    print(f"\n{'=' * 70}")
    print(f"Training {display_name} [{block_type}] | params={n_params:,} | device={device}")
    print(f"{'=' * 70}")

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_samples += labels.size(0)

        scheduler.step()

        train_loss = running_loss / running_samples
        train_acc = running_correct / running_samples
        val_metrics = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']*100:.2f}%"
        )

    train_time_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, criterion, device)
    latency_ms = measure_inference_latency_ms(model, device=device)

    print(
        f"-> Test Accuracy: {test_metrics['accuracy']*100:.2f}% | "
        f"Test Loss: {test_metrics['loss']:.4f} | "
        f"Macro F1: {test_metrics['macro_f1']*100:.2f}% | "
        f"Train Time: {train_time_sec:.1f}s | "
        f"Latency (B=128): {latency_ms:.2f} ms"
    )

    return {
        "block_type": block_type,
        "display_name": display_name,
        "parameters": n_params,
        "best_val_acc": best_val_acc,
        "test_acc": test_metrics["accuracy"],
        "test_loss": test_metrics["loss"],
        "test_macro_f1": test_metrics["macro_f1"],
        "train_time_sec": train_time_sec,
        "inference_latency_ms_b128": latency_ms,
        "history": history,
    }


def save_comparison_plot(results: List[Dict[str, Any]], out_path: Path) -> None:
    color_map = {spec[0]: spec[2] for spec in MODEL_SPECS}
    epochs = list(range(1, len(results[0]["history"]["val_acc"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Validation Accuracy Curves
    ax = axes[0]
    for r in results:
        c = color_map[r["block_type"]]
        lw = 2.4 if r["block_type"].startswith("pyra") else 1.8
        ax.plot(
            epochs,
            [a * 100 for a in r["history"]["val_acc"]],
            marker="o",
            markersize=4,
            linewidth=lw,
            color=c,
            label=r["display_name"],
        )
    ax.set_title("Validation Accuracy vs. Epoch", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 2: Validation Loss Curves
    ax = axes[1]
    for r in results:
        c = color_map[r["block_type"]]
        lw = 2.4 if r["block_type"].startswith("pyra") else 1.8
        ax.plot(
            epochs,
            r["history"]["val_loss"],
            marker="o",
            markersize=4,
            linewidth=lw,
            color=c,
            label=r["display_name"],
        )
    ax.set_title("Validation Loss vs. Epoch", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Test Accuracy vs. Parameter Count (Efficiency)
    ax = axes[2]
    label_offsets = {
        "standard_3x3x2": (0, -28),
        "single_5x5": (0, -28),
        "pyra": (0, -28),
        "pyra_fused": (0, 12),
    }
    for r in results:
        c = color_map[r["block_type"]]
        params_k = r["parameters"] / 1000.0
        acc_pct = r["test_acc"] * 100.0
        ax.scatter(
            params_k,
            acc_pct,
            s=140,
            color=c,
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
        )
        ax.annotate(
            f"{r['display_name']}\n({params_k:.1f}K, {acc_pct:.2f}%)",
            xy=(params_k, acc_pct),
            xytext=label_offsets.get(r["block_type"], (0, 12)),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold" if r["block_type"].startswith("pyra") else "normal",
        )
    ax.set_title("Test Accuracy vs. Parameter Count", fontsize=11, fontweight="bold")
    ax.set_xlabel("Trainable Parameters (Thousands)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.margins(x=0.28, y=0.30)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "KORTEKS Remake — Pyra-Block Viability Benchmark on MNIST",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST Viability Benchmark for Pyra-Blocks")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device()
    print(f"Running MNIST Pyra-Block viability benchmark on device={device}")

    train_loader, val_loader, test_loader = get_mnist_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=5000,
        seed=args.seed,
        download=True,
    )

    results: List[Dict[str, Any]] = []
    for block_type, display_name, _ in MODEL_SPECS:
        res = train_and_evaluate(
            block_type=block_type,
            display_name=display_name,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            base_channels=args.base_channels,
            seed=args.seed,
            device=device,
        )
        results.append(res)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "base_channels": args.base_channels,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "device": str(device),
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "test_samples": len(test_loader.dataset),
        },
        "models": results,
    }
    json_path = results_dir / "mnist_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_path = results_dir / "mnist_comparison.png"
    save_comparison_plot(results, plot_path)

    print("\n" + "=" * 86)
    print("FINAL SUMMARY (MNIST Test Set — 10,000 images)")
    print("=" * 86)
    header = f"{'Model':<28} {'Params':>10} {'Best Val':>10} {'Test Acc':>10} {'Test Loss':>10} {'Macro F1':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['display_name']:<28} "
            f"{r['parameters']:>10,} "
            f"{r['best_val_acc']*100:>9.2f}% "
            f"{r['test_acc']*100:>9.2f}% "
            f"{r['test_loss']:>10.4f} "
            f"{r['test_macro_f1']*100:>9.2f}%"
        )
    print(f"\nSaved metrics to: {json_path}")
    print(f"Saved plot to:    {plot_path}")


if __name__ == "__main__":
    main()
