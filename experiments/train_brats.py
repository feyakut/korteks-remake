"""Resumable 3D brain tumor segmentation training script (S3D-UNet & SP-Net).

Designed for MSD Task01_BrainTumour on CUDA GPUs (Colab Pro L4 / A100):
  - Mixed precision (bf16 on Ampere/Ada GPUs, fp16 fallback)
  - Foreground-biased 3D patch training + Gaussian sliding-window validation
  - Automatic checkpointing (last.pt + best.pt) and seamless --resume support
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from korteks.data.brats import (
    MSDBrainTumourDataset,
    discover_msd_cases,
    preprocess_msd_to_cache,
    split_cases,
)
from korteks.losses import DeepSupervisionLoss, DiceCELoss
from korteks.metrics import compute_brats_dice, sliding_window_inference_3d
from korteks.models import build_s3d_unet, build_sp_net


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_dtype(requested: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or requested == "off":
        return None
    if requested == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        print("Warning: bf16 not supported on this GPU, falling back to fp16.")
        return torch.float16
    if requested == "fp16":
        return torch.float16
    # auto: prefer bf16 on Ampere/Ada (L4/A100), else fp16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def build_model(args: argparse.Namespace) -> nn.Module:
    if args.model == "s3d_unet":
        return build_s3d_unet(
            in_channels=4,
            num_classes=4,
            base_channels=args.base_channels,
            num_levels=args.num_levels,
            dropout=args.dropout,
            deep_supervision=args.deep_supervision,
        )
    if args.model == "sp_net":
        return build_sp_net(
            in_channels=4,
            num_classes=4,
            base_channels=args.base_channels,
            num_levels=args.num_levels,
            blocks_per_stage=args.blocks_per_stage,
            lightweight_io_blocks=not args.no_lightweight_io,
            dropout=args.dropout,
            deep_supervision=args.deep_supervision,
        )
    raise ValueError(f"Unsupported model: {args.model!r}")


def load_case_list(args: argparse.Namespace) -> Tuple[List[Dict[str, str]], bool]:
    """Return ``(cases, is_cached)`` from either cache manifest or raw MSD directory."""
    if args.cache_dir is not None:
        cache_dir = Path(args.cache_dir)
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.exists():
            if args.msd_dir is None:
                raise FileNotFoundError(
                    f"Cache manifest not found at {manifest_path}. Provide --msd-dir to build it."
                )
            preprocess_msd_to_cache(args.msd_dir, cache_dir, max_cases=args.max_cases)
        cases = json.loads(manifest_path.read_text(encoding="utf-8"))
        if args.max_cases is not None:
            cases = cases[: args.max_cases]
        return cases, True

    if args.msd_dir is None:
        raise ValueError("Provide either --cache-dir or --msd-dir.")
    cases = discover_msd_cases(args.msd_dir)
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    return cases, False


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    patch_size: Tuple[int, int, int],
    overlap: float,
    sw_batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> Dict[str, float]:
    model.eval()
    wt_scores: List[float] = []
    tc_scores: List[float] = []
    et_scores: List[float] = []
    mean_scores: List[float] = []

    for images, labels in tqdm(val_loader, desc="Validating (3D SW)", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = sliding_window_inference_3d(
            model=model,
            volume=images,
            patch_size=patch_size,
            overlap=overlap,
            num_classes=4,
            sw_batch_size=sw_batch_size,
            amp_dtype=amp_dtype,
        )
        preds = logits.argmax(dim=1)[0]
        metrics = compute_brats_dice(preds, labels[0], label_scheme="msd")
        wt_scores.append(metrics["dice_wt"])
        tc_scores.append(metrics["dice_tc"])
        et_scores.append(metrics["dice_et"])
        mean_scores.append(metrics["dice_mean"])

    return {
        "dice_wt": float(np.mean(wt_scores)),
        "dice_tc": float(np.mean(tc_scores)),
        "dice_et": float(np.mean(et_scores)),
        "dice_mean": float(np.mean(mean_scores)),
    }


def make_lr_lambda(warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train S3D-UNet or SP-Net on MSD Task01_BrainTumour")
    parser.add_argument("--model", type=str, choices=["s3d_unet", "sp_net"], default="sp_net")
    parser.add_argument("--msd-dir", type=str, default=None, help="Path to unpacked Task01_BrainTumour")
    parser.add_argument("--cache-dir", type=str, default=None, help="Path to preprocessed .npy SSD cache")
    parser.add_argument("--preprocess-only", action="store_true", help="Only build SSD cache and exit")
    parser.add_argument("--output-dir", type=str, default="runs/sp_net", help="Checkpoint & log directory")

    # Model config
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--num-levels", type=int, default=5)
    parser.add_argument("--blocks-per-stage", type=int, default=1, help="SP-Blocks per deep level (SP-Net)")
    parser.add_argument("--no-lightweight-io", action="store_true", help="Disable lightweight L1 blocks in SP-Net")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--deep-supervision", action="store_true")

    # Training config
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--fg-prob", type=float, default=0.67)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--sw-overlap", type=float, default=0.25)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--amp-dtype", type=str, choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-cases", type=int, default=None, help="Cap dataset size for quick tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from output-dir/last.pt if present")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate output-dir/best.pt on val set")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.preprocess_only:
        if not args.msd_dir or not args.cache_dir:
            raise ValueError("--preprocess-only requires both --msd-dir and --cache-dir")
        out = preprocess_msd_to_cache(args.msd_dir, args.cache_dir, max_cases=args.max_cases)
        print(f"Preprocessed cache ready at: {out.resolve()}")
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(args.amp_dtype, device)
    use_amp = amp_dtype is not None
    use_scaler = amp_dtype == torch.float16

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    cases, is_cached = load_case_list(args)
    train_cases, val_cases = split_cases(cases, val_fraction=args.val_fraction, seed=args.seed)
    patch_tuple = (args.patch_size, args.patch_size, args.patch_size)

    train_ds = MSDBrainTumourDataset(
        train_cases,
        patch_size=patch_tuple,
        train=True,
        fg_prob=args.fg_prob,
        cached=is_cached,
        seed=args.seed,
    )
    val_ds = MSDBrainTumourDataset(
        val_cases,
        patch_size=patch_tuple,
        train=False,
        cached=is_cached,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(0, min(2, args.num_workers)),
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = output_dir / "last.pt"
    best_ckpt_path = output_dir / "best.pt"
    history_path = output_dir / "history.json"

    print(
        f"Model: {args.model} | Params: {n_params:,} | Device: {device} | AMP: {amp_dtype} | "
        f"Train/Val cases: {len(train_cases)}/{len(val_cases)} | Patch: {patch_tuple}"
    )

    if args.eval_only:
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        ckpt_cfg = ckpt.get("config", {})
        if ckpt_cfg.get("deep_supervision", False) and not args.deep_supervision:
            args.deep_supervision = True
            model = build_model(args).to(device)
        model.load_state_dict(ckpt["model_state"])
        metrics = evaluate_validation(
            model,
            val_loader,
            patch_size=patch_tuple,
            overlap=args.sw_overlap,
            sw_batch_size=args.sw_batch_size,
            device=device,
            amp_dtype=amp_dtype,
        )
        print(
            f"[EVAL best.pt] Mean Dice: {metrics['dice_mean']*100:.2f}% | "
            f"WT: {metrics['dice_wt']*100:.2f}% | "
            f"TC: {metrics['dice_tc']*100:.2f}% | "
            f"ET: {metrics['dice_et']*100:.2f}%"
        )
        (output_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return

    base_loss = DiceCELoss(num_classes=4, dice_weight=1.0, ce_weight=1.0)
    criterion = DeepSupervisionLoss(base_loss) if args.deep_supervision else base_loss

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=make_lr_lambda(args.warmup_epochs, args.epochs)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_mean_dice = -1.0
    history: Dict[str, Any] = {
        "model": args.model,
        "parameters": n_params,
        "config": vars(args),
        "epochs": [],
    }

    if args.resume and last_ckpt_path.exists():
        print(f"Resuming from checkpoint: {last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if use_scaler and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_mean_dice = float(ckpt.get("best_mean_dice", -1.0))
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        print(f"Resumed at epoch {start_epoch} (best_mean_dice={best_mean_dice*100:.2f}%)")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs:03d}", leave=False)
        for step_idx, (images, labels) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
                scaled_loss = loss / args.grad_accum

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{running_loss / steps:.4f}")

        scheduler.step()
        train_loss = running_loss / max(1, steps)
        epoch_sec = time.perf_counter() - t0
        peak_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )

        record: Dict[str, Any] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "epoch_sec": epoch_sec,
            "peak_vram_gb": peak_gb,
        }

        should_val = (epoch % args.val_every == 0) or (epoch == args.epochs)
        if should_val:
            val_metrics = evaluate_validation(
                model=model,
                val_loader=val_loader,
                patch_size=patch_tuple,
                overlap=args.sw_overlap,
                sw_batch_size=args.sw_batch_size,
                device=device,
                amp_dtype=amp_dtype,
            )
            record.update(val_metrics)
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | loss={train_loss:.4f} | "
                f"Mean={val_metrics['dice_mean']*100:.2f}% "
                f"(WT={val_metrics['dice_wt']*100:.2f}%, "
                f"TC={val_metrics['dice_tc']*100:.2f}%, "
                f"ET={val_metrics['dice_et']*100:.2f}%) | "
                f"{epoch_sec:.1f}s | VRAM={peak_gb:.2f}GB"
            )
            if val_metrics["dice_mean"] > best_mean_dice:
                best_mean_dice = val_metrics["dice_mean"]
                torch.save(
                    {
                        "epoch": epoch,
                        "model": args.model,
                        "model_state": model.state_dict(),
                        "best_mean_dice": best_mean_dice,
                        "val_metrics": val_metrics,
                        "config": vars(args),
                    },
                    best_ckpt_path,
                )
        else:
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | loss={train_loss:.4f} | "
                f"lr={record['lr']:.2e} | {epoch_sec:.1f}s | VRAM={peak_gb:.2f}GB"
            )

        history["epochs"].append(record)
        history["best_mean_dice"] = best_mean_dice
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        torch.save(
            {
                "epoch": epoch,
                "model": args.model,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if use_scaler else None,
                "best_mean_dice": best_mean_dice,
                "config": vars(args),
            },
            last_ckpt_path,
        )

    print(f"\nTraining complete! Best Val Mean Dice: {best_mean_dice*100:.2f}%")
    print(f"Checkpoints saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
