"""
Prequential (online) MDL: the number of bits needed to transmit the
labels Y to a receiver who already has X, if sender and receiver share a
model that is refit as more (X, Y) pairs are revealed (Rissanen; Voita &
Titov, 2020's MDL probing). This is a "function complexity" notion of
MDL, complementing the raw-image-compression MDL in dataset.py (which
measures data complexity -- how hard the image is to describe -- and
never involves the label Y or any model at all).

Protocol (the standard block/"online code" approximation): split N
examples/class into increasing blocks (reusing sample_complexity.py's
N_LIST = [2, 5, 10, 20, 50, 100, 200, 400]). For each block boundary
[n_prev, n_curr), train a fresh model on the first n_prev examples/class
(or use the uninformed uniform predictor if n_prev == 0, i.e. no training
data yet), then charge -log2 P(y|x) for every example in the next block
[n_prev, n_curr), using that model. Total code length = sum of block
costs, in bits. Lower = cheaper to learn = lower "function complexity".

This reuses the feature-rendering machinery from sample_complexity.py,
and is directly comparable in bits to V-information (same units: bits of
label entropy), unlike the raw MDL proxy in dataset.py.

Usage:
    python prequential_mdl.py --features shape solid stripes checker gradient noise blobs
    python prequential_mdl.py --save results/prequential_mdl.json
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dataset import SHAPES
from models import SmallCNN, normalize, train_fixed_epochs
from sample_complexity import FEATURES, N_LIST, render

EPOCHS = 15
BATCH_SIZE = 16
LR = 1e-3
LOG2_K = math.log2(len(SHAPES))


def make_nested_examples(feature, max_n_per_class, rng):
    """Per-class list of image tensors in deterministic generation order,
    so prefixes/blocks can be obtained by direct slicing (a size-n prefix
    of a size-n' > n run is identical, as required for a valid online
    code -- training data only ever grows, nothing is resampled)."""
    per_class = [[] for _ in SHAPES]
    for class_id in range(len(SHAPES)):
        for _ in range(max_n_per_class):
            img = render(feature, class_id, rng)
            x = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1)
            per_class[class_id].append(x)
    return per_class


def slice_dataset(per_class, lo, hi):
    xs, ys = [], []
    for class_id, examples in enumerate(per_class):
        for x in examples[lo:hi]:
            xs.append(x)
            ys.append(class_id)
    if not xs:
        return None
    return TensorDataset(torch.stack(xs), torch.tensor(ys))


def block_cost_bits(model, block_ds, device):
    """-log2 P(y|x) summed over the block. `model=None` means no training
    data yet -> uninformed uniform predictor (log2(K) bits/example)."""
    if block_ds is None:
        return 0.0
    if model is None:
        return LOG2_K * len(block_ds)
    loader = DataLoader(block_ds, batch_size=64)
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = normalize(x.to(device)), y.to(device)
            total += F.cross_entropy(model(x), y, reduction="sum").item()
    return total / math.log(2)


def prequential_bits(feature, device, seed=0):
    rng = random.Random(seed)
    max_n = N_LIST[-1]
    per_class = make_nested_examples(feature, max_n, rng)

    boundaries = [0] + N_LIST
    total_bits = 0.0
    block_costs = []

    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        prefix_ds = slice_dataset(per_class, 0, lo)

        if prefix_ds is None:
            model = None
        else:
            model = SmallCNN(n_classes=len(SHAPES)).to(device)
            train_loader = DataLoader(prefix_ds, batch_size=BATCH_SIZE, shuffle=True)
            train_fixed_epochs(model, train_loader, device, EPOCHS, LR)

        block_ds = slice_dataset(per_class, lo, hi)
        cost = block_cost_bits(model, block_ds, device)
        total_bits += cost
        block_costs.append({"lo": lo, "hi": hi, "bits": cost})

    return total_bits, block_costs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None,
                     help="optional path to save results as JSON")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}\n")

    results = {}
    for feature in args.features:
        total_bits, block_costs = prequential_bits(feature, device, args.seed)
        results[feature] = {"total_bits": total_bits, "blocks": block_costs}
        print(f"{feature:10s}  prequential MDL = {total_bits:9.1f} bits")
        for b in block_costs:
            print(f"    [{b['lo']:4d},{b['hi']:4d})  {b['bits']:8.2f} bits")

    print(f"\n{'feature':10s} | {'prequential MDL (bits)':>22s}")
    print("-" * 36)
    for feature, r in sorted(results.items(), key=lambda kv: kv[1]["total_bits"]):
        print(f"{feature:10s} | {r['total_bits']:22.1f}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({"n_list": N_LIST, "results": results}, indent=2))
        print(f"\nsaved to {args.save}")

    return results


if __name__ == "__main__":
    main()
