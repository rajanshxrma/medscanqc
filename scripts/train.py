#!/usr/bin/env python3
"""Train the 3D U-Net baseline on Task04_Hippocampus.

Usage:
  python scripts/train.py                       # full dataset, default split
  python scripts/train.py --data-dir data/fixture --epochs 2 --n-eval 2  # CI

Prints one progress line per epoch so long real runs stay visibly active.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medscanqc.config import CHECKPOINT_DIR, RANDOM_SEED, RAW_DATA_DIR  # noqa: E402
from medscanqc.dataset import HippocampusDataset, find_cases  # noqa: E402
from medscanqc.losses import DiceBCELoss  # noqa: E402
from medscanqc.unet import UNet3D  # noqa: E402


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=60, help="cases held out for eval (rest are train)")
    ap.add_argument("--max-cases", type=int, default=None, help="cap total cases used (for CI)")
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "unet3d.pt")
    ap.add_argument("--split-file", type=Path, default=CHECKPOINT_DIR / "split.json")
    args = ap.parse_args()

    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    all_cases = find_cases(args.data_dir / "imagesTr", args.data_dir / "labelsTr")
    if args.max_cases:
        all_cases = all_cases[: args.max_cases]
    if len(all_cases) < args.n_eval + 2:
        raise SystemExit(
            f"only {len(all_cases)} cases found in {args.data_dir}, need > {args.n_eval + 2}"
        )

    shuffled = all_cases[:]
    random.Random(RANDOM_SEED).shuffle(shuffled)
    eval_cases = shuffled[: args.n_eval]
    train_cases = shuffled[args.n_eval :]

    print(f"device={pick_device()} train_cases={len(train_cases)} eval_cases={len(eval_cases)}", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with open(args.split_file, "w") as f:
        json.dump(
            {
                "train_case_ids": [c[0] for c in train_cases],
                "eval_case_ids": [c[0] for c in eval_cases],
                "seed": RANDOM_SEED,
            },
            f,
            indent=2,
        )

    device = pick_device()
    train_ds = HippocampusDataset(train_cases)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = UNet3D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = DiceBCELoss()

    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for img, lbl, _case_ids in train_loader:
            img, lbl = img.to(device), lbl.to(device)
            opt.zero_grad()
            logits = model(img)
            loss = loss_fn(logits, lbl)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        mean_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - t_start
        history.append({"epoch": epoch, "train_loss": mean_loss, "elapsed_sec": round(elapsed, 1)})
        print(
            f"epoch {epoch:3d}/{args.epochs}  train_loss={mean_loss:.4f}  elapsed={elapsed:.1f}s",
            flush=True,
        )

    torch.save({"model_state_dict": model.state_dict(), "history": history}, args.checkpoint)
    print(f"saved checkpoint -> {args.checkpoint}", flush=True)


if __name__ == "__main__":
    main()
