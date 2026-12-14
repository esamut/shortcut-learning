"""
Generates the figures for the write-up from the saved JSON results in
results/ (produced by dataset.py, sample_complexity.py, v_information.py,
prequential_mdl.py, predict_pc.py, train.py, and waterbirds_experiment.py,
all via their --save flags). Run the experiments first (see README.md /
run_all.sh), then:

    python plots.py

Figures are written to results/figures/.
"""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

TRAIN_FAMILIES = ["solid", "checker", "stripes", "gradient", "noise", "blobs"]
SHAPE_LEVELS = ["shape", "shape_simple", "shape_medium", "shape_complex"]
COLORS = plt.get_cmap("tab10").colors


def load(name):
    return json.loads((RESULTS_DIR / name).read_text())


def load_if_exists(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


# --------------------------------------------------------------------------
# 1. p-sweep: conflict accuracy vs p, one line per background family.
# (Test accuracy is omitted -- it's noisy and not the signal that matters;
# conflict accuracy IS the shortcut-reliance measurement.)
# --------------------------------------------------------------------------
def plot_p_sweep():
    fig, ax = plt.subplots(figsize=(7, 5))

    for i, family in enumerate(TRAIN_FAMILIES):
        data = load_if_exists(f"train_{family}.json")
        if data is None:
            continue
        ps = [r["p"] for r in data["results"]]
        conflict_acc = [r["conflict_acc"] for r in data["results"]]
        ax.plot(ps, conflict_acc, marker="o", label=family, color=COLORS[i % len(COLORS)])

    ax.set_xlabel("p (shape/background correlation)")
    ax.set_ylabel("conflict accuracy (background forced to disagree)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Shortcut strength across background families\n(lower = stronger reliance on the background shortcut)")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p_sweep.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Sample-complexity curves: accuracy vs N, one line per feature
# --------------------------------------------------------------------------
def plot_sample_complexity():
    data = load("sample_complexity.json")
    threshold = data["threshold"]

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (feature, r) in enumerate(data["results"].items()):
        ns = [n for n, _ in r["curve"]]
        accs = [a for _, a in r["curve"]]
        color = COLORS[i % len(COLORS)]
        ax.plot(ns, accs, marker="o", label=f"{feature} (N*={r['n_star']})", color=color)

    ax.axhline(threshold, color="gray", linestyle="--", linewidth=1, label=f"threshold={threshold}")
    ax.set_xscale("log")
    ax.set_xlabel("N (training examples per class)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Sample complexity: accuracy vs. N, feature alone")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sample_complexity.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. V-information heatmap: feature x model capacity
# --------------------------------------------------------------------------
def plot_v_information():
    data = load("v_information.json")
    models = data["models"]
    features = list(next(iter(data["results"].values())).keys())

    matrix = [[data["results"][m][f]["i_v"] for m in models] for f in features]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1.585, aspect="auto")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)
    for i in range(len(features)):
        for j in range(len(models)):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center",
                     color="white" if matrix[i][j] < 1.0 else "black", fontsize=8)
    ax.set_title("V-information I_V(X->Y) (bits) by model capacity")
    fig.colorbar(im, ax=ax, label="bits")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v_information_heatmap.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. MDL bar chart: shapes and backgrounds on one axis
# --------------------------------------------------------------------------
def plot_mdl():
    data = load("mdl_report.json")
    shapes = data["shapes"]
    backgrounds = data["backgrounds"]

    labels = list(shapes.keys()) + list(backgrounds.keys())
    values = list(shapes.values()) + list(backgrounds.values())
    kinds = ["shape"] * len(shapes) + ["background"] * len(backgrounds)
    order = sorted(range(len(values)), key=lambda i: values[i])
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    kinds = [kinds[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["tab:orange" if k == "shape" else "tab:blue" for k in kinds]
    ax.barh(labels, values, color=colors)
    ax.set_xscale("log")
    ax.set_xlabel("MDL proxy (bits, log scale)")
    ax.set_title("MDL: shapes (orange) vs. backgrounds (blue)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mdl_bars.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 5. Master comparison: does each measure predict shortcut strength?
# raw MDL vs. sample complexity vs. prequential MDL, each against
# conflict_acc@p=1.0, side by side -- the full progression from "no
# relationship" to "best predictor found".
# --------------------------------------------------------------------------
def plot_master_comparison():
    mdl = load("mdl_report.json")["backgrounds"]
    sc = load("sample_complexity.json")["results"]
    pmdl = load("prequential_mdl.json")["results"]

    families = [f for f in TRAIN_FAMILIES if (RESULTS_DIR / f"train_{f}.json").exists()]
    conflict_at_1 = {}
    for f in families:
        data = load(f"train_{f}.json")
        conflict_at_1[f] = next(r["conflict_acc"] for r in data["results"] if r["p"] == 1.0)

    panels = [
        ("MDL (bits, log scale)", [mdl[f] for f in families], "tab:blue", "Raw MDL"),
        ("sample complexity N* (log scale)", [sc[f]["n_star"] or 1000 for f in families],
         "tab:orange", "Sample complexity"),
        ("prequential MDL (bits, log scale)", [pmdl[f]["total_bits"] for f in families],
         "tab:green", "Prequential MDL"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, (xlabel, xs, color, title) in zip(axes, panels):
        ys = [conflict_at_1[f] for f in families]
        ax.scatter(xs, ys, s=60, color=color)
        for f, x, y in zip(families, xs, ys):
            ax.annotate(f, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("conflict acc @ p=1.0\n(higher = weaker shortcut)")

    fig.suptitle("Does each measure predict shortcut strength? (worst to best, left to right)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "master_comparison.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 6. Architecture dependence: full_cnn vs mlp, for a family where V-info
# predicts a big difference (noise) and one where it predicts no difference
# (checker)
# --------------------------------------------------------------------------
def plot_architecture_comparison():
    """All six families, full_cnn (original 7-point grid) vs mlp (refined
    0.1-step grid, results/refined_mlp/), restyled to match Figure 1."""
    families = ["solid", "gradient", "stripes", "checker", "noise", "blobs"]
    refined_cnn = RESULTS_DIR / "refined"
    refined_mlp = RESULTS_DIR / "refined_mlp"
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), sharex=True, sharey=True,
                             layout="constrained")

    for ax, family in zip(axes.flat, families):
        cnn_path = refined_cnn / f"train_{family}.json"
        cnn = json.loads(cnn_path.read_text()) if cnn_path.exists() else None
        if cnn is not None:
            ps = [r["p"] for r in cnn["results"]]
            conflict_acc = [r["conflict_acc"] for r in cnn["results"]]
            ax.plot(ps, conflict_acc, marker="o", ms=3.5, lw=1.7, label="full_cnn", color="#1b6484")
        mlp_path = refined_mlp / f"train_{family}.json"
        if mlp_path.exists():
            mlp = json.loads(mlp_path.read_text())
            ps = [r["p"] for r in mlp["results"]]
            conflict_acc = [r["conflict_acc"] for r in mlp["results"]]
            ax.plot(ps, conflict_acc, marker="o", ms=3.5, lw=1.7, label="mlp", color="#a74703")
        ax.axhline(0.5, color="#555555", ls="--", lw=1)
        ax.set_title(family.capitalize(), loc="left", weight="bold")
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, .2, .4, .6, .8, 1],
               yticks=[0, .25, .5, .75, 1])
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Training match probability  p")
    fig.supylabel("Conflict accuracy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)

    fig.savefig(FIG_DIR / "architecture_comparison.png", dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------
# 7. Waterbirds: the same conflict-accuracy curve as in the synthetic task
# --------------------------------------------------------------------------
def plot_waterbirds():
    sweep = load_if_exists("waterbirds_p_sweep.json")
    if sweep is None:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.45), layout="constrained")
    rows = sweep["results"]
    below_half = load_if_exists("waterbirds_p_sweep_below_half.json")
    if below_half is not None:
        if below_half["protocol"] != sweep["protocol"]:
            raise ValueError("Waterbirds sweeps use different protocols.")
        rows = sorted(rows + below_half["results"], key=lambda row: row["p"])
    ps = [row["p"] for row in rows]
    conflict = [row["conflict_acc"] for row in rows]
    ax.axvline(0.5, color="#737373", lw=1, ls=":", label="Independence")
    ax.plot(ps, conflict, color="#1b6484", marker="o", ms=3.5, lw=1.7,
            label="Measured accuracy")
    labels = [(p, acc) for p, acc in zip(ps, conflict) if p in (ps[0], 0.5, ps[-1])]
    for p, acc in labels:
        offset, align = (-5, "right") if p == ps[-1] else (5, "left")
        percent = (100 * Decimal(str(acc))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        ax.annotate(f"{percent}%", (p, acc), xytext=(offset, 18 if p == ps[-1] else 12),
                    textcoords="offset points", ha=align)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="Training match probability  p",
           ylabel="Conflict accuracy", xticks=[0, .2, .4, .6, .8, 1],
           yticks=[0, .25, .5, .75, 1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(FIG_DIR / "waterbirds.png", dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------
# 8. Direct p_c prediction: predicted vs. actual p_c (leave-one-out) for
# each of the 4 measures, with a y=x reference line and RMSE annotated.
# This is the actual quantitative predictive test, not just a ranking.
# --------------------------------------------------------------------------
def plot_predict_pc():
    data = load_if_exists("predict_pc.json")
    if data is None:
        return

    measures = data["measures"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5), sharex=True, sharey=True)

    for ax, (name, m) in zip(axes.flat, measures.items()):
        y, preds, families = m["y"], m["preds"], m["families"]
        ax.scatter(y, preds, s=50, color="tab:purple")
        for f, actual, pred in zip(families, y, preds):
            ax.annotate(f, (actual, pred), textcoords="offset points", xytext=(4, 4), fontsize=7)
        lo, hi = min(y + preds) - 0.05, max(y + preds) + 0.05
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.5, label="y = x (perfect)")
        ax.set_title(f"{name}\nLOO RMSE = {m['rmse']:.3f}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.grid(alpha=0.3)

    axes[1, 0].set_xlabel("actual p_c")
    axes[1, 1].set_xlabel("actual p_c")
    axes[0, 0].set_ylabel("predicted p_c (leave-one-out)")
    axes[1, 0].set_ylabel("predicted p_c (leave-one-out)")

    fig.suptitle(f"Leave-one-out prediction of p_c (threshold={data['threshold']})\n"
                 "points closer to the dashed line = better prediction")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "predict_pc.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 9. Shape-complexity axis: MDL (flat/blind), sample complexity (coarse),
# and the actual p-sweep (dramatic early shortcut takeover) in one figure.
# --------------------------------------------------------------------------
def plot_shape_complexity():
    pmdl = load_if_exists("shape_level_prequential_mdl.json")
    pmdl_orig = load_if_exists("prequential_mdl.json")
    if pmdl is None or pmdl_orig is None:
        return

    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")

    levels = ["shape", "shape_simple", "shape_medium", "shape_complex"]
    paths = ["train_solid.json", "train_shape_simple.json",
             "train_shape_medium.json", "train_shape_complex.json"]
    labels = ["Triangle/circle/square (original)", "3/4/5-sided polygons",
              "5/7/9-sided polygons", "9/12/16-sided polygons"]
    palette = ["#1b6484", "#a74703", "#78388c", "#12816b"]

    for level, path_name, label, color in zip(levels, paths, labels, palette):
        data = load_if_exists(path_name)
        if data is None:
            continue
        ps = [r["p"] for r in data["results"]]
        conflict_acc = [r["conflict_acc"] for r in data["results"]]
        left.plot(ps, conflict_acc, marker="o", ms=3.5, lw=1.7, label=label, color=color)
    left.axhline(0.5, color="#555555", ls="--", lw=1)
    left.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, .2, .4, .6, .8, 1],
             yticks=[0, .25, .5, .75, 1], xlabel="Training match probability  p",
             ylabel="Conflict accuracy")
    left.set_title("Conflict accuracy by shape set", loc="left", weight="bold")
    left.legend(fontsize=7, frameon=False)
    left.spines[["top", "right"]].set_visible(False)

    bits = [pmdl_orig["results"]["shape"]["total_bits"]] + [
        pmdl["results"][level]["total_bits"] for level in
        ["shape_simple", "shape_medium", "shape_complex"]]
    bar_labels = ["Triangle/\ncircle/square", "3/4/5\nsides", "5/7/9\nsides", "9/12/16\nsides"]
    right.bar(bar_labels, bits, color=palette, width=0.55)
    right.set(ylabel="Prequential MDL (bits)")
    right.set_title("Code length for the isolated shapes", loc="left", weight="bold")
    right.spines[["top", "right"]].set_visible(False)

    fig.savefig(FIG_DIR / "shape_complexity.png", dpi=180)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_mdl()
    plot_sample_complexity()
    plot_v_information()
    plot_p_sweep()
    plot_master_comparison()
    plot_architecture_comparison()
    plot_waterbirds()
    plot_predict_pc()
    plot_shape_complexity()
    print(f"figures written to {FIG_DIR}/")


if __name__ == "__main__":
    main()
