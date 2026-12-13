"""
Empirical sample-complexity probe: how many training examples does a small
CNN need to learn to classify *background alone* (no shape) for each
background family, and separately, *shape alone* (no background)? This
directly operationalizes the "sample complexity" measure (Shalev-Shwartz
and Ben-David, 2014), as opposed to the compression-based MDL proxy used
in dataset.py.

We need both sides of the comparison: the whole premise of using these
backgrounds as shortcuts is that they are *easier* (lower sample
complexity) than the shapes themselves -- this script lets us check that
assumption empirically instead of just asserting it.

For each feature (a background family, or "shape") we train SmallCNN
(models.py) from scratch on N examples per class, for increasing N, and
record test accuracy on a fixed held-out set. The sample complexity is
(informally) the smallest N at which test accuracy crosses a target
threshold -- lower N* means "easier to learn".

Usage:
    python sample_complexity.py --features shape solid gradient noise stripes checker blobs
    python sample_complexity.py --features shape blobs --save results/sample_complexity.json
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from dataset import (BACKGROUNDS, IMG_SIZE, SHAPE_LEVELS, SHAPES, draw_background,
                      draw_shape, draw_shape_at_level)
from models import SmallCNN, accuracy, train_fixed_epochs

SHAPE_LEVEL_FEATURES = [f"shape_{level}" for level in SHAPE_LEVELS]
FEATURES = ["shape"] + BACKGROUNDS + SHAPE_LEVEL_FEATURES
N_LIST = [2, 5, 10, 20, 50, 100, 200, 400]
TEST_N_PER_CLASS = 200
EPOCHS = 15
BATCH_SIZE = 16
LR = 1e-3
THRESHOLD = 0.9


def _on_white_canvas(shape_img):
    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
    canvas.paste(shape_img, (0, 0), shape_img)
    return canvas


def render(feature, class_id, rng):
    """Render one example of `feature` for `class_id`.

    `feature` is "shape" or "shape_<level>" (renders the shape, isolated on
    a neutral white background, no bg pattern) or a background family name
    (renders the background pattern alone, no shape).
    """
    if feature.startswith("shape_"):
        level = feature[len("shape_"):]
        return _on_white_canvas(draw_shape_at_level(level, class_id, rng))
    if feature == "shape":
        return _on_white_canvas(draw_shape(SHAPES[class_id], rng))
    return draw_background(feature, class_id, rng)


def make_tensor_dataset(feature, n_per_class, rng):
    xs, ys = [], []
    for class_id in range(len(SHAPES)):
        for _ in range(n_per_class):
            img = render(feature, class_id, rng)
            x = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1)
            xs.append(x)
            ys.append(class_id)
    return TensorDataset(torch.stack(xs), torch.tensor(ys))


def train_and_eval(feature, n_per_class, test_ds, device, seed):
    rng = random.Random(seed)
    train_ds = make_tensor_dataset(feature, n_per_class, rng)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    model = SmallCNN(n_classes=len(SHAPES)).to(device)
    train_fixed_epochs(model, train_loader, device, EPOCHS, LR)

    return accuracy(model, test_loader, device)


def sample_complexity_of(acc_by_n, threshold=THRESHOLD):
    for n, acc in acc_by_n:
        if acc >= threshold:
            return n
    return None  # never reached threshold within N_LIST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None,
                     help="optional path to save results as JSON")
    args = ap.parse_args()

    torch.manual_seed(args.seed)  # model init + DataLoader shuffling
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}\n")

    results = {}
    for feature in args.features:
        print(f"== {feature} ==")
        rng = random.Random(args.seed + 1000)
        test_ds = make_tensor_dataset(feature, TEST_N_PER_CLASS, rng)

        acc_by_n = []
        for n in N_LIST:
            acc = train_and_eval(feature, n, test_ds, device, seed=args.seed)
            acc_by_n.append((n, acc))
            print(f"  N/class={n:4d}  acc={acc:.3f}")

        n_star = sample_complexity_of(acc_by_n)
        print(f"  -> sample complexity (N for acc >= {THRESHOLD}): {n_star}\n")
        results[feature] = {"curve": acc_by_n, "n_star": n_star}

    print(f"{'feature':10s} | {'N* (acc>=%.2f)' % THRESHOLD}")
    print("-" * 32)
    for feature, r in results.items():
        n_star = r["n_star"] if r["n_star"] is not None else f">{N_LIST[-1]}"
        print(f"{feature:10s} | {n_star}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({
            "threshold": THRESHOLD, "n_list": N_LIST, "results": results,
        }, indent=2))
        print(f"\nsaved to {args.save}")

    return results


if __name__ == "__main__":
    main()
