"""
Rigorous V-information probe (Xu, Zhao, Song, Stewart and Ermon, 2020;
Ethayarajh et al., 2022; used for visual feature reliance in An et al.,
2024).

"Bounded computation" means a bounded *model family* V (see models.py for
the linear/mlp/local_cnn/full_cnn hierarchy), not a bounded data budget --
an earlier version of this script varied data budget with a single fixed
architecture and ended up just re-deriving the sample-complexity curve.
Here we fix a large, saturating amount of data and instead vary model
capacity.

The "no-input" baseline H_V(Y) is *learned*, not assumed to be the
closed-form log2(K): we train each model family on a constant (blank)
input to predict Y, using the same procedure as the real-input model.
This also means H_V(Y) only depends on the model family and the label
marginal (the same balanced 3-class distribution for every feature here),
so we only need to compute it once per model, not once per (model,
feature) pair.

Both the null model and the real-input model are trained with early
stopping on a held-out validation split (models.train_until_converged),
and I_V is estimated on a third, held-out test split never used for
training or early stopping -- otherwise H_V(Y|X) would be biased downward
by overfitting.

    I_V(X -> Y) = H_V(Y) - H_V(Y|X)

Usage:
    python v_information.py --features shape solid stripes checker gradient noise blobs \
                             --models linear mlp local_cnn full_cnn
    python v_information.py --save results/v_information.json
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import IMG_SIZE, SHAPES
from models import (ALL_MODELS, MODEL_FACTORIES, bits_per_example,
                     logreg_test_bits, train_until_converged)
from sample_complexity import FEATURES, make_tensor_dataset

N_TRAIN_PER_CLASS = 300
N_VAL_PER_CLASS = 50
N_TEST_PER_CLASS = 150
BATCH_SIZE = 32


def make_splits(feature, rng):
    train_ds = make_tensor_dataset(feature, N_TRAIN_PER_CLASS, rng)
    val_ds = make_tensor_dataset(feature, N_VAL_PER_CLASS, rng)
    test_ds = make_tensor_dataset(feature, N_TEST_PER_CLASS, rng)
    return train_ds, val_ds, test_ds


def make_null_dataset(n_per_class):
    """Constant gray input, varying label -- used to estimate H_V(Y)."""
    n_classes = len(SHAPES)
    x = torch.full((n_per_class * n_classes, 3, IMG_SIZE, IMG_SIZE), 0.5)
    y = torch.tensor([c for c in range(n_classes) for _ in range(n_per_class)])
    return TensorDataset(x, y)


def h_v_y_of(model_name, device):
    """H_V(Y): learned null-input baseline (depends only on the model
    family and the label marginal, not on any feature)."""
    if model_name == "linear":
        return logreg_test_bits(make_null_dataset(N_TRAIN_PER_CLASS),
                                 make_null_dataset(N_VAL_PER_CLASS),
                                 make_null_dataset(N_TEST_PER_CLASS))
    null_train = DataLoader(make_null_dataset(N_TRAIN_PER_CLASS),
                             batch_size=BATCH_SIZE, shuffle=True)
    null_val = DataLoader(make_null_dataset(N_VAL_PER_CLASS), batch_size=64)
    null_test = DataLoader(make_null_dataset(N_TEST_PER_CLASS), batch_size=64)
    null_model = MODEL_FACTORIES[model_name](len(SHAPES)).to(device)
    train_until_converged(null_model, null_train, null_val, device)
    return bits_per_example(null_model, null_test, device)


def _deterministic_seed(*parts):
    """Python's built-in hash() is randomized per-process for strings
    (PYTHONHASHSEED), so using it for RNG seeding silently breaks
    reproducibility across runs even with a fixed --seed. Use a stable hash
    instead."""
    key = "|".join(str(p) for p in parts).encode()
    return int(hashlib.md5(key).hexdigest(), 16) % 10_000


def h_v_y_given_x_of(model_name, feature, device, seed):
    rng = random.Random(seed + _deterministic_seed(model_name, feature))
    train_ds, val_ds, test_ds = make_splits(feature, rng)

    if model_name == "linear":
        return logreg_test_bits(train_ds, val_ds, test_ds)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)
    test_loader = DataLoader(test_ds, batch_size=64)
    model = MODEL_FACTORIES[model_name](len(SHAPES)).to(device)
    train_until_converged(model, train_loader, val_loader, device)
    return bits_per_example(model, test_loader, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None,
                     help="optional path to save results as JSON")
    args = ap.parse_args()

    torch.manual_seed(args.seed)  # model init + DataLoader shuffling
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"train/val/test per class: {N_TRAIN_PER_CLASS}/{N_VAL_PER_CLASS}/{N_TEST_PER_CLASS}\n")

    results = {m: {} for m in args.models}
    for model_name in args.models:
        print(f"=== model: {model_name} ===")
        h_v_y = h_v_y_of(model_name, device)
        print(f"  H_V(Y)  (null input) = {h_v_y:.3f} bits")

        for feature in args.features:
            h_v_y_given_x = h_v_y_given_x_of(model_name, feature, device, args.seed)
            i_v = h_v_y - h_v_y_given_x
            results[model_name][feature] = {"h_v_y_given_x": h_v_y_given_x, "i_v": i_v}
            print(f"    {feature:10s}  H_V(Y|X)={h_v_y_given_x:6.3f}  I_V={i_v:6.3f} bits")
        print()

    header = f"{'feature':10s} | " + " | ".join(f"{m:>10s}" for m in args.models)
    print(header)
    print("-" * len(header))
    for feature in args.features:
        row = " | ".join(f"{results[m][feature]['i_v']:10.3f}" for m in args.models)
        print(f"{feature:10s} | {row}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({"models": args.models, "results": results}, indent=2))
        print(f"\nsaved to {args.save}")

    return results


if __name__ == "__main__":
    main()
