"""
Minimal training/eval loop for the shortcut-learning experiment (see
README.md). Trains a model (from models.py's architecture hierarchy --
mlp / local_cnn / full_cnn) from scratch per D_p dataset produced by
`dataset.py`, then reports:

  - test accuracy       (same correlation structure as train)
  - conflict accuracy   (background always disagrees with the shape)

A large drop between the two indicates the model has latched onto the
background shortcut rather than the shape.

`--model` lets you swap the production architecture (default `full_cnn`,
i.e. SmallCNN). This is the key lever for testing whether `p_c` itself
shifts with architecture, and whether that shift is predicted by that
architecture's own sample-complexity/V-information profile (see
results/v_information.json) -- since both measures are defined relative
to a specific observer, this is the natural way to test architecture
dependence (as opposed to just comparing measures for one fixed model).

Usage:
    python train.py --data data --p 0.0 0.5 0.8 0.9 0.95 1.0
    python train.py --data data_noise --model mlp --p 0.0 0.5 0.8 0.9 0.95 1.0 \
                     --save results/train_noise_mlp.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from dataset import SHAPES
from models import MODEL_FACTORIES, accuracy, train_fixed_epochs


class ShapeDataset(Dataset):
    """Class-to-index mapping is derived from the labels actually present
    in the split (sorted for a stable, deterministic order), rather than
    hardcoded to SHAPES -- needed since shape-level (n-gon) datasets use
    labels like "ngon3"/"ngon9" instead of triangle/circle/square."""
    def __init__(self, split_dir: Path, class_to_idx: dict = None):
        self.dir = split_dir
        with open(split_dir / "labels.csv") as f:
            self.rows = list(csv.DictReader(f))
        if class_to_idx is None:
            labels = sorted({r["shape_label"] for r in self.rows})
            class_to_idx = {s: i for i, s in enumerate(labels)}
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = Image.open(self.dir / row["filename"]).convert("RGB")
        x = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1)
        y = self.class_to_idx[row["shape_label"]]
        return x, y


def train_one(p_dir: Path, model_name: str, epochs: int, batch_size: int, lr: float, device):
    train_ds = ShapeDataset(p_dir / "train")
    class_to_idx = train_ds.class_to_idx  # shared across splits for a consistent label order
    test_ds = ShapeDataset(p_dir / "test", class_to_idx)
    conflict_ds = ShapeDataset(p_dir / "test_conflict", class_to_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    conflict_loader = DataLoader(conflict_ds, batch_size=batch_size)

    model = MODEL_FACTORIES[model_name](len(class_to_idx)).to(device)
    train_fixed_epochs(model, train_loader, device, epochs, lr)

    test_acc = accuracy(model, test_loader, device)
    conflict_acc = accuracy(model, conflict_loader, device)
    return test_acc, conflict_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--model", choices=list(MODEL_FACTORIES), default="full_cnn",
                     help="production architecture (default: full_cnn, i.e. SmallCNN)")
    ap.add_argument("--p", type=float, nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save", type=Path, default=None,
                     help="optional path to save results as JSON")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)  # model init + DataLoader shuffling
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, model: {args.model}\n")
    print(f"{'p':>6} | {'test acc':>9} | {'conflict acc':>13}")
    print("-" * 36)

    results = []
    for p in args.p:
        p_dir = args.data / f"p_{p:.2f}"
        test_acc, conflict_acc = train_one(p_dir, args.model, args.epochs,
                                            args.batch_size, args.lr, device)
        results.append({"p": p, "test_acc": test_acc, "conflict_acc": conflict_acc})
        print(f"{p:6.2f} | {test_acc:9.3f} | {conflict_acc:13.3f}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({
            "data_dir": str(args.data), "model": args.model,
            "epochs": args.epochs, "results": results,
        }, indent=2))
        print(f"\nsaved to {args.save}")

    return results


if __name__ == "__main__":
    main()
