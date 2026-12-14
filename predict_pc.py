"""
Directly test the project's core question: can a complexity measure,
computed *without* sweeping p, predict where p_c (the shortcut takeover
threshold) actually falls for a given background family?

Previous analyses only checked whether a measure *ranks* families in the
same order as shortcut strength at a single point (p=1.0). This script
goes further: it (1) defines p_c precisely as the interpolated p where a
family's conflict accuracy crosses below a threshold, from the existing
p-sweep curves in results/train_*.json, and (2) fits a simple regression
from each complexity measure to p_c, evaluated via leave-one-out
cross-validation across the 6 background families -- an actual predictive
test, not just a correlation/ranking check.

Usage:
    python predict_pc.py
    python predict_pc.py --threshold 0.5
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

RESULTS_DIR = Path("results")
FAMILIES = ["solid", "checker", "stripes", "gradient", "noise", "blobs"]


def load(name):
    return json.loads((RESULTS_DIR / name).read_text())


def compute_pc(ps, ca, threshold):
    """Interpolated p where conflict accuracy first crosses below
    `threshold`, scanning from low to high p. Returns None if the curve
    never crosses (shortcut never takes over within the sampled range)."""
    for i in range(len(ps) - 1):
        p0, p1 = ps[i], ps[i + 1]
        c0, c1 = ca[i], ca[i + 1]
        if c0 >= threshold > c1:
            # linear interpolation between (p0, c0) and (p1, c1)
            frac = (c0 - threshold) / (c0 - c1)
            return p0 + frac * (p1 - p0)
    return None


def loo_linear_fit(xs, ys):
    """Leave-one-out linear regression y = a + b*x. Returns (predictions,
    rmse, mae, full-fit (a,b) for reference/plotting)."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    n = len(xs)
    preds = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        A = np.vstack([np.ones(mask.sum()), xs[mask]]).T
        coef, *_ = np.linalg.lstsq(A, ys[mask], rcond=None)
        preds[i] = coef[0] + coef[1] * xs[i]
    rmse = float(np.sqrt(np.mean((preds - ys) ** 2)))
    mae = float(np.mean(np.abs(preds - ys)))
    A_full = np.vstack([np.ones(n), xs]).T
    coef_full, *_ = np.linalg.lstsq(A_full, ys, rcond=None)
    return preds, rmse, mae, tuple(coef_full)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.5,
                     help="conflict-accuracy threshold defining p_c")
    ap.add_argument("--sweep-dir", type=Path, default=RESULTS_DIR,
                    help="directory with train_<family>.json; probes still come from results/")
    ap.add_argument("--vinfo-models", nargs="+", default=["full_cnn"],
                    help="observer model(s) from v_information.json to include as predictors")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    # 1. Compute p_c per family from the existing p-sweep curves
    pcs = {}
    for fam in FAMILIES:
        d = json.loads((args.sweep_dir / f"train_{fam}.json").read_text())
        ps = [r["p"] for r in d["results"]]
        ca = [r["conflict_acc"] for r in d["results"]]
        pc = compute_pc(ps, ca, args.threshold)
        pcs[fam] = pc

    print(f"p_c (conflict acc crosses below {args.threshold}), interpolated from the p-sweep:\n")
    for fam, pc in pcs.items():
        print(f"  {fam:10s} p_c = {pc:.3f}" if pc is not None else f"  {fam:10s} p_c = (never crosses)")
    print()

    usable = {f: pc for f, pc in pcs.items() if pc is not None}
    families = list(usable.keys())
    y = [usable[f] for f in families]
    if len(y) < 3:
        raise SystemExit("At least three observed crossings are needed for leave-one-out fitting.")
    baseline_preds = [(sum(y) - target) / (len(y) - 1) for target in y]
    baseline = {
        "families": families, "y": y, "preds": baseline_preds,
        "rmse": float(np.sqrt(np.mean((np.array(baseline_preds) - y) ** 2))),
    }

    # 2. Gather each complexity measure for the same families
    mdl = load("mdl_report.json")["backgrounds"]
    sc = load("sample_complexity.json")["results"]
    pmdl = load("prequential_mdl.json")["results"]
    vinfo = load("v_information.json")["results"]

    measures = {
        "log2(raw MDL)": [math.log2(mdl[f]) for f in families],
        "log2(N*)": [math.log2(sc[f]["n_star"] or 1000) for f in families],
        "log2(prequential MDL)": [math.log2(pmdl[f]["total_bits"]) for f in families],
    }
    for model_name in args.vinfo_models:
        measures[f"V-info ({model_name})"] = [vinfo[model_name][f]["i_v"] for f in families]

    # 3. Leave-one-out predictive test for each measure
    print(f"{'measure':24s} | {'LOO RMSE':>9s} | {'LOO MAE':>9s} | {'slope sign':>10s}")
    print("-" * 62)
    results = {}
    for name, xs in measures.items():
        preds, rmse, mae, (a, b) = loo_linear_fit(xs, y)
        results[name] = {"rmse": rmse, "mae": mae, "intercept": a, "slope": b,
                          "xs": xs, "y": y, "families": families, "preds": preds.tolist()}
        print(f"{name:24s} | {rmse:9.3f} | {mae:9.3f} | {'+' if b > 0 else '-':>10s}")

    print(f"\n{'family':10s} | {'p_c (actual)':>12s} | " +
          " | ".join(f"{m.split('(')[0].strip():>14s} (pred)" for m in measures))
    for i, fam in enumerate(families):
        row = " | ".join(f"{results[m]['preds'][i]:20.3f}" for m in measures)
        print(f"{fam:10s} | {y[i]:12.3f} | {row}")

    print(f"\nMean baseline LOO RMSE: {baseline['rmse']:.3f}")
    out = {"threshold": args.threshold, "pcs": pcs, "baseline": baseline, "measures": results}
    output = args.output or args.sweep_dir / "predict_pc.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"saved to {output}")


if __name__ == "__main__":
    main()
