"""
Real-data validation on Waterbirds (Sagawa et al., 2020), per reviewer
feedback. We don't have bird/background segmentation masks, so instead of
isolating "bird alone" / "background alone" (our synthetic methodology),
we adapt the approach to what's actually standard in the MDL/V-information
probing literature for real data: run the *same* sample-complexity and
prequential-MDL pipeline on the *same* full (uncropped) photos, once with
y = bird type (landbird/waterbird) as the label, once with y = place
(land/water background) as the label. The V-information probe likewise compares the two attributes using full
photos, with a separate fitted class-prior baseline per attribute. These
probes measure attribute predictability, not which cue the classifier uses.

We also build our own p-sweep: the dataset gives us all 4 groups
(landbird/land, landbird/water, waterbird/land, waterbird/water), so we
can vary the match probability p by resampling training and evaluation
images separately from the source train and test splits. Conflict
accuracy is a diagnostic of reliance, not a direct measurement of which
attribute the model uses.

Usage:
    python waterbirds_experiment.py cache          # one-time: download+decode+cache images
    python waterbirds_experiment.py sample-complexity
    python waterbirds_experiment.py prequential-mdl
    python waterbirds_experiment.py v-information
    python waterbirds_experiment.py p-sweep --p 0.5 0.7 0.8 0.9 0.95 1.0
"""
import argparse
import io
import json
import math
import random
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from models import (SmallCNN, accuracy, bits_per_example, normalize,
                    train_fixed_epochs, train_until_converged)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 64
CACHE_PATH = Path("results/waterbirds_cache.pt")
RESULTS_DIR = Path("results")
PROTOCOL = "source-split-v1"
PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/grodino/waterbirds/resolve/main/data/train-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/grodino/waterbirds/resolve/main/data/test-00000-of-00001.parquet",
}
N_LIST = [5, 10, 20, 50, 100, 200, 400]
EPOCHS = 15
BATCH_SIZE = 16
LR = 1e-3
THRESHOLD = 0.9


# --------------------------------------------------------------------------
# Download + decode + cache
# --------------------------------------------------------------------------
def build_cache():
    import pyarrow.parquet as pq

    tmp_dir = Path("/tmp/wb")
    tmp_dir.mkdir(exist_ok=True)
    xs, ys, places = [], [], []
    split_sizes = {}

    for split, url in PARQUET_URLS.items():
        path = tmp_dir / f"{split}.parquet"
        if not path.exists():
            print(f"downloading {split}...")
            urllib.request.urlretrieve(url, path)
        t = pq.read_table(path, columns=["image", "label", "place"])
        d = t.to_pydict()
        split_sizes[split] = t.num_rows
        print(f"decoding {split}: {len(d['label'])} images...")
        for img_struct, y, place in zip(d["image"], d["label"], d["place"]):
            img = Image.open(io.BytesIO(img_struct["bytes"])).convert("RGB")
            img = img.resize((IMG_SIZE, IMG_SIZE))
            x = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1)
            xs.append(x)
            ys.append(y)
            places.append(place)

    data = {"x": torch.stack(xs), "y": torch.tensor(ys), "place": torch.tensor(places),
            "n_source_train": split_sizes["train"]}  # cache order: train, then test
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Don't replace a working cache if serialization fails or is interrupted.
    with tempfile.TemporaryDirectory(dir=CACHE_PATH.parent) as tmp:
        staged = Path(tmp) / CACHE_PATH.name
        torch.save(data, staged)
        staged.replace(CACHE_PATH)
    print(f"cached {split_sizes} to {CACHE_PATH}")


def load_cache():
    if not CACHE_PATH.exists():
        raise SystemExit(f"No cache at {CACHE_PATH}. Run `python waterbirds_experiment.py cache` first.")
    data = torch.load(CACHE_PATH, weights_only=True)
    n_train = data.get("n_source_train")
    if not isinstance(n_train, int) or not 0 < n_train < len(data["y"]):
        raise SystemExit(
            f"{CACHE_PATH} does not record the source split boundary. "
            "Run `python waterbirds_experiment.py cache` to rebuild it before training."
        )
    return data


def source_indices(data):
    n_train = data["n_source_train"]
    return range(n_train), range(n_train, len(data["y"]))


def group_indices(data, indices):
    """Group only the rows belonging to the requested source split."""
    y, place = data["y"].tolist(), data["place"].tolist()
    groups = {(yy, pp): [] for yy in (0, 1) for pp in (0, 1)}
    for i in indices:
        groups[y[i], place[i]].append(i)
    return groups


# --------------------------------------------------------------------------
# Sample complexity / prequential MDL, predicting EITHER y OR place from
# the full (uncropped) image -- no isolation needed.
# --------------------------------------------------------------------------
def make_dataset(data, indices, label_key):
    x = data["x"][indices]
    y = data[label_key][indices]
    return TensorDataset(x, y)


def sample_complexity(label_key, data, rng, seed=0):
    train_idx, test_idx = source_indices(data)
    pool_idx = list(train_idx)
    rng.shuffle(pool_idx)
    test_ds = make_dataset(data, list(test_idx), label_key)
    test_loader = DataLoader(test_ds, batch_size=64)

    acc_by_n = []
    for n in N_LIST:
        train_idx = pool_idx[:n * 2]  # nominal per-class budget; not stratified
        if len(train_idx) < n * 2:
            break
        train_ds = make_dataset(data, train_idx, label_key)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        torch.manual_seed(seed)
        model = SmallCNN(n_classes=2).to(DEVICE)
        train_fixed_epochs(model, train_loader, DEVICE, EPOCHS, LR)
        acc = accuracy(model, test_loader, DEVICE)
        acc_by_n.append((n, acc))
        print(f"  N={n:4d}  acc={acc:.3f}")

    n_star = next((n for n, a in acc_by_n if a >= THRESHOLD), None)
    return acc_by_n, n_star


def prequential_mdl(label_key, data, rng, seed=0):
    train_idx, _ = source_indices(data)
    all_idx = list(train_idx)
    if len(all_idx) < 2 * N_LIST[-1]:
        raise ValueError("Source training split is too small for the MDL block schedule.")
    rng.shuffle(all_idx)
    LOG2_K = 1.0  # uniform code over two classes

    boundaries = [0] + N_LIST
    total_bits = 0.0
    block_costs = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        prefix_idx = all_idx[:lo * 2]
        block_idx = all_idx[lo * 2:hi * 2]
        block_ds = make_dataset(data, block_idx, label_key)
        block_loader = DataLoader(block_ds, batch_size=64)

        if not prefix_idx:
            cost = LOG2_K * len(block_ds)
        else:
            train_ds = make_dataset(data, prefix_idx, label_key)
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
            torch.manual_seed(seed)
            model = SmallCNN(n_classes=2).to(DEVICE)
            train_fixed_epochs(model, train_loader, DEVICE, EPOCHS, LR)
            model.eval()
            total = 0.0
            with torch.no_grad():
                for x, y in block_loader:
                    x, y = normalize(x.to(DEVICE)), y.to(DEVICE)
                    total += F.cross_entropy(model(x), y, reduction="sum").item()
            cost = total / math.log(2)
        total_bits += cost
        block_costs.append({"lo": lo, "hi": hi, "bits": cost})
        print(f"  [{lo:4d},{hi:4d})  {cost:8.2f} bits")

    return total_bits, block_costs


def v_information(data, seed=0):
    source_train, source_test = source_indices(data)
    train_idx, val_idx = [], []
    rng = random.Random(seed)
    for group in group_indices(data, source_train).values():
        if len(group) < 2:
            raise ValueError("Each source training group needs at least two photos.")
        rng.shuffle(group)
        n_val = max(1, round(0.2 * len(group)))
        train_idx.extend(group[n_val:])
        val_idx.extend(group[:n_val])
    test_idx = list(source_test)
    max_epochs, patience, batch_size = 20, 4, 64
    out = {"protocol": PROTOCOL, "seed": seed, "model": "full_cnn",
           "device": DEVICE.type, "n_train": len(train_idx), "n_val": len(val_idx),
           "n_test": len(test_idx), "max_epochs": max_epochs, "patience": patience,
           "batch_size": batch_size, "lr": LR, "null": "empirical training class prior",
           "results": {}}
    for label_key, name in [("y", "bird_type"), ("place", "background_place")]:
        train_ds = make_dataset(data, train_idx, label_key)
        val_ds = make_dataset(data, val_idx, label_key)
        test_ds = make_dataset(data, test_idx, label_key)
        train_y, test_y = train_ds.tensors[1], test_ds.tensors[1]
        counts = torch.bincount(train_y, minlength=2)
        prior = counts.double() / len(train_y)
        h_y = -prior[test_y].log2().mean().item()
        torch.manual_seed(seed)
        model = SmallCNN(n_classes=2).to(DEVICE)
        print(f"== {name} ==", flush=True)
        train_until_converged(
            model, DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(val_ds, batch_size=batch_size), DEVICE,
            max_epochs=max_epochs, patience=patience, lr=LR,
        )
        test_loader = DataLoader(test_ds, batch_size=batch_size)
        h_y_given_x = bits_per_example(model, test_loader, DEVICE)
        out["results"][name] = {
            "train_class_counts": counts.tolist(),
            "test_class_counts": torch.bincount(test_y, minlength=2).tolist(),
            "h_v_y": h_y, "h_v_y_given_x": h_y_given_x, "i_v": h_y - h_y_given_x,
            "test_acc": accuracy(model, test_loader, DEVICE),
        }
        print(f"  prior={h_y:.3f}, image={h_y_given_x:.3f}, I_V={h_y - h_y_given_x:.3f} bits/photo")
    return out


# --------------------------------------------------------------------------
# Custom p-sweep: resample the 4 groups at a chosen correlation p
# --------------------------------------------------------------------------
def build_p_split(groups, p, n_per_class, rng, force_conflict=False):
    xs_idx, ys = [], []
    for y in (0, 1):
        matched, mismatched = groups[(y, y)], groups[(y, 1 - y)]
        for _ in range(n_per_class):
            use_matched = (not force_conflict) and (rng.random() < p)
            pool = matched if use_matched else mismatched
            xs_idx.append(rng.choice(pool))
            ys.append(y)
    return xs_idx, ys


def run_p_sweep(p_values, n_train_per_class, n_test_per_class, data, seed=0):
    source_train, source_test = source_indices(data)
    train_groups = group_indices(data, source_train)
    test_groups = group_indices(data, source_test)
    for name, groups in [("train", train_groups), ("test", test_groups)]:
        if not all(groups.values()):
            raise ValueError(f"Source {name} split must contain all four Waterbirds groups.")
        print(f"source {name} group sizes: " + str({k: len(v) for k, v in groups.items()}))

    # Reuse exactly the same held-out conflict examples at every p. Sampling
    # is still with replacement *within* each source split, for rare groups.
    conflict_idx, conflict_y = build_p_split(
        test_groups, 0.0, n_test_per_class, random.Random(seed + 2), force_conflict=True)
    conflict_ds = TensorDataset(data["x"][conflict_idx], torch.tensor(conflict_y))
    results = []
    for p in p_values:
        train_idx, train_y = build_p_split(
            train_groups, p, n_train_per_class, random.Random(seed))
        test_idx, test_y = build_p_split(
            test_groups, p, n_test_per_class, random.Random(seed + 1))
        train_ds = TensorDataset(data["x"][train_idx], torch.tensor(train_y))
        test_ds = TensorDataset(data["x"][test_idx], torch.tensor(test_y))

        torch.manual_seed(seed)
        model = SmallCNN(n_classes=2).to(DEVICE)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        train_fixed_epochs(model, train_loader, DEVICE, 8, 1e-3)

        test_acc = accuracy(model, DataLoader(test_ds, batch_size=64), DEVICE)
        conflict_acc = accuracy(model, DataLoader(conflict_ds, batch_size=64), DEVICE)
        results.append({"p": p, "test_acc": test_acc, "conflict_acc": conflict_acc})
        print(f"  p={p:.2f}  test_acc={test_acc:.3f}  conflict_acc={conflict_acc:.3f}")
    return results


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cache")
    sc_p = sub.add_parser("sample-complexity")
    sc_p.add_argument("--seed", type=int, default=0)
    pm_p = sub.add_parser("prequential-mdl")
    pm_p.add_argument("--seed", type=int, default=0)
    vi_p = sub.add_parser("v-information")
    vi_p.add_argument("--seed", type=int, default=0)
    ps_p = sub.add_parser("p-sweep")
    ps_p.add_argument("--p", type=float, nargs="+", required=True)
    ps_p.add_argument("--n-train-per-class", type=int, default=300)
    ps_p.add_argument("--n-test-per-class", type=int, default=100)
    ps_p.add_argument("--seed", type=int, default=0)
    ps_p.add_argument("--save", type=Path, default=RESULTS_DIR / "waterbirds_p_sweep.json")
    args = ap.parse_args()

    if args.cmd == "cache":
        build_cache()
        return

    data = load_cache()
    print(f"device: {DEVICE}")
    print(f"loaded {len(data['y'])} cached images\n")

    if args.cmd == "sample-complexity":
        out = {"protocol": PROTOCOL}
        for label_key, name in [("y", "bird_type"), ("place", "background_place")]:
            print(f"== {name} ==")
            rng = random.Random(args.seed)
            acc_by_n, n_star = sample_complexity(label_key, data, rng, args.seed)
            out[name] = {"curve": acc_by_n, "n_star": n_star}
            print(f"  -> N* = {n_star}\n")
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "waterbirds_sample_complexity.json").write_text(json.dumps(out, indent=2))
        print("saved to results/waterbirds_sample_complexity.json")

    elif args.cmd == "prequential-mdl":
        out = {"protocol": PROTOCOL}
        for label_key, name in [("y", "bird_type"), ("place", "background_place")]:
            print(f"== {name} ==")
            rng = random.Random(args.seed)
            total_bits, blocks = prequential_mdl(label_key, data, rng, args.seed)
            out[name] = {"total_bits": total_bits, "blocks": blocks}
            print(f"  -> total = {total_bits:.1f} bits\n")
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "waterbirds_prequential_mdl.json").write_text(json.dumps(out, indent=2))
        print("saved to results/waterbirds_prequential_mdl.json")

    elif args.cmd == "v-information":
        out = v_information(data, args.seed)
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / "waterbirds_v_information.json"
        path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"saved to {path}")

    elif args.cmd == "p-sweep":
        results = run_p_sweep(args.p, args.n_train_per_class, args.n_test_per_class,
                              data, args.seed)
        args.save.parent.mkdir(parents=True, exist_ok=True)
        out = {"protocol": PROTOCOL, "seed": args.seed,
               "n_train_per_class": args.n_train_per_class,
               "n_test_per_class": args.n_test_per_class, "results": results}
        args.save.write_text(json.dumps(out, indent=2) + "\n")
        print(f"saved to {args.save}")


if __name__ == "__main__":
    main()
