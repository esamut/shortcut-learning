# Which Notion of Complexity Governs Shortcut Learning?

Given a dataset where a label is spuriously correlated with a background
feature at rate `p`, which notion of "complexity" (sample complexity,
MDL, or V-information) best predicts `p_c`, the point where a model
starts relying on the shortcut instead of the real signal?

This repo generates synthetic shape-on-background images, trains small
models under varying correlation `p`, computes four complexity measures
in isolation, and tests whether they predict shortcut behavior. Then it
validates the result on a second, independent complexity axis and on a
real dataset (Waterbirds).

All models are small (the main architecture is 286K parameters), so
everything runs comfortably on CPU. No GPU required.

![6 background families x 3 shape classes, matched correlation (p=1).](samples/background_families.png)

Each row is a background family (solid, gradient, stripes, checker, noise,
blobs), each column a shape class, correctly correlated. There's also an
n-gon shape-complexity axis (`--shape-level simple/medium/complex`):

![Shape-complexity levels: simple (triangle/square/pentagon), medium (pentagon/heptagon/nonagon), complex (nonagon/12-gon/16-gon, nearly indistinguishable).](samples/shape_complexity_levels.png)

And the real Waterbirds validation set (2 examples per group: landbird/land,
landbird/water, waterbird/land, waterbird/water):

![Waterbirds: 2 examples per group.](samples/waterbirds_groups.png)

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Reproducing experiments

```bash
./run_all.sh
```

Runs every experiment in order and regenerates all figures. Takes about
1.5-2 hours on CPU. Waterbirds needs internet access once (~450MB
download, cached afterward, gitignored). See the script for the
individual commands if you want to run a subset.

## The four complexity measures

- **Raw MDL** (`dataset.py`). `zlib`-compressed size of the image, in
  bits. A standard Kolmogorov-complexity proxy that measures the
  complexity of the data, not of any label-predicting function.
- **Sample complexity** (`sample_complexity.py`). Smallest N (examples
  per class) at which a fixed model reaches 90% test accuracy on a
  feature alone.
- **V-information** (`v_information.py`; Xu et al. 2020). $I_V(X \to Y) =
  H_V(Y) - H_V(Y \mid X)$, where both terms are the best achievable loss
  (no-input baseline vs. real input) for a bounded model family $V$.
  Computed across a capacity hierarchy: `linear` -> `mlp` -> `local_cnn`
  (fixed small receptive field) -> `full_cnn`.
- **Prequential MDL** (`prequential_mdl.py`; Rissanen; Voita & Titov
  2020). Split N examples into increasing blocks, train on each prefix,
  charge $-\log_2 P(y\mid x)$ on the next block (uniform predictor for
  the first block, before any training data exists). Sum over all
  blocks, in bits. Unlike raw MDL this is a genuine function-complexity
  measure.

## Files

- `dataset.py` generates `D_p` datasets: shapes (triangle/circle/square,
  the label, or an n-gon complexity sweep via `--shape-level`)
  composited onto backgrounds (the spurious feature) whose class
  identity is carried by a structural parameter, never color (see table
  below). Also computes raw MDL, a shape-complexity MDL sweep
  (`shape-levels`), and a background spatial-frequency MDL sweep
  (`bg-frequency`).
- `models.py` has the model hierarchy and shared training utilities.
- `train.py` trains a model (`--model` selects `mlp`/`local_cnn`/
  `full_cnn`) on a `D_p` dataset and reports test vs. conflict accuracy
  to locate `p_c`.
- `sample_complexity.py`, `v_information.py`, `prequential_mdl.py` are
  the three model-based complexity measures, computed on features in
  isolation.
- `predict_pc.py` defines `p_c` precisely (interpolated threshold
  crossing on the p-sweep curve) and fits a leave-one-out regression
  from each measure to `p_c`. This is a genuine predictive test, not
  just a ranking/correlation check.
- `waterbirds_experiment.py` is the real-data validation on Waterbirds
  (Sagawa et al., 2020). No segmentation masks needed: it runs sample
  complexity and prequential MDL for bird type vs. background place
  directly on full photos, and builds a resampled p-sweep from the
  dataset's 4 natural groups. Downloads the dataset via a HuggingFace
  mirror (the data itself is released for non-commercial research and
  educational use only, which applies to the data, not to the code
  here, which is MIT-licensed).
- `plots.py` regenerates all figures from `results/*.json`.

## Background families

Class identity is carried by a structural parameter, never hue, so the
family choice genuinely changes what signal is exploitable:

| family   | class signal                             |
|----------|-------------------------------------------|
| solid    | grayscale intensity level                  |
| gradient | gradient direction                         |
| stripes  | stripe orientation                         |
| checker  | checker block size                         |
| noise    | noise variance level                       |
| blobs    | number of randomly placed blobs (count)    |

## Usage

```bash
# Generate a D_p dataset and find p_c
.venv/bin/python dataset.py generate --p 0.0 0.5 0.7 0.8 0.9 0.95 1.0 \
    --bg-family solid --out data
.venv/bin/python train.py --data data --p 0.0 0.5 0.7 0.8 0.9 0.95 1.0

# Isolated-feature complexity measures
.venv/bin/python sample_complexity.py --features shape solid checker noise blobs
.venv/bin/python v_information.py --features shape solid checker noise blobs
.venv/bin/python prequential_mdl.py --features shape solid checker noise blobs

# MDL-only, no training
.venv/bin/python dataset.py report
```

## What was found

![p-sweep: conflict accuracy vs. p for all 6 background families.](results/figures/p_sweep.png)

Raw MDL doesn't predict shortcut strength. `solid` (MDL about 300 bits)
and `noise` (MDL about 87,000 bits) produce nearly identical shortcut
curves, a 300x MDL gap with no corresponding behavioral difference. It
measures how hard the image is to compress, not how hard the label is
to learn.

Sample complexity gets the big picture right but is coarse. `shape`
needs about 200 examples/class to learn, while five of six backgrounds
need only 2-10. That gap is what drives shortcut learning: whenever
background sample complexity is far below the shape's, the shortcut
fully takes over by `p=1`. We built `blobs` (count randomly placed
blobs, with ink area equalized across classes to block a trivial
brightness shortcut) to match the shape's sample complexity, around
200-400. With `blobs`, the shortcut never fully takes over, even at
`p=1`. But sample complexity ties pairs (`noise`/`gradient` at N*=2,
`checker`/`stripes` at N*=10) whose real shortcut strength differs a
lot.

Prequential MDL resolves those ties and is the best single-architecture
predictor we found. It keeps charging bits for every example at every
later stage of training, not just whether a single accuracy threshold
was crossed, so it catches cases like `gradient` that are nominally
accurate early but still slightly miscalibrated later.

![Does each measure predict shortcut strength? Raw MDL (no relationship) vs. sample complexity (rough, ties) vs. prequential MDL (clean monotonic), worst to best, left to right.](results/figures/master_comparison.png)

A leave-one-out regression test (`predict_pc.py`) confirms this
quantitatively: prequential MDL and V-information both predict the
precise `p_c` transition point with about 0.12 RMSE (on a 0-1 scale),
vs. about 0.15 for raw MDL and 0.19 for sample complexity, the worst of
the four despite being decent at ranking final shortcut strength.

![Leave-one-out prediction of p_c for each measure: predicted vs. actual, closer to the dashed y=x line is better.](results/figures/predict_pc.png)

`p_c` also depends on the architecture, not just the dataset.
V-information is defined relative to a specific model family. Swapping
the production architecture from `full_cnn` to `mlp` made the `noise`
shortcut, strong under `full_cnn`, nearly vanish, since `mlp`
structurally can't compute the local-variance trick `noise` requires.
Meanwhile `checker`, which only needs nonlinearity and not a receptive
field, produced an identical shortcut under both architectures, exactly
as predicted in advance from each architecture's own V-information.

![The architecture-dependence result: swapping full_cnn for mlp makes the noise shortcut nearly vanish while checker's shortcut stays identical.](results/figures/architecture_comparison.png)

This replicates independently on a second complexity axis. We added a
foreground axis (shapes generalized to n-gons with increasingly close
vertex counts, hence harder to tell apart) and found the same pattern:
raw MDL blind to it, sample complexity ties cases it shouldn't,
prequential MDL tracking `p_c` cleanly. Pairing harder shapes with the
same fixed background also shows the shortcut can dominate from `p=0.5`
or even `p=0` when the foreground alone is too hard to learn reliably.

![Foreground complexity axis: raw MDL flat/blind, sample complexity differentiates, the actual p-sweep shows a dramatic early shortcut takeover for harder shapes.](results/figures/shape_complexity.png)

It holds up on real data too. On Waterbirds, measuring sample
complexity and prequential MDL for "bird type" vs. "background scene"
directly on full photos (no segmentation needed) correctly predicted
background as the dominant shortcut, confirmed by an actual resampled
correlation sweep (conflict accuracy dropping from 0.57 to 0.16 as
correlation increases).

## Related work

- Hermann, Mobahi, Fel & Mozer (2024), ["On the Foundations of Shortcut
  Learning"](https://arxiv.org/abs/2310.16228): the predictivity/availability
  framework, and evidence that architecture (linear vs. shallow nonlinear)
  affects shortcut bias.
- An, Geva, Hakimi & Belinkov (2024), ["Understanding Visual Feature
  Reliance through the Lens of Complexity"](https://arxiv.org/abs/2407.06076):
  the V-information feature-complexity metric used here.
- Marty, Elmoznino, Gagnon et al. (2026), ["A Compression Perspective on
  Simplicity Bias"](https://arxiv.org/abs/2603.25839): an MDL-based account
  of simplicity bias.
- Qiu, Kuang & Goel (2024), ["Complexity Matters: Dynamics of Feature
  Learning in the Presence of Spurious
  Correlations"](https://arxiv.org/abs/2403.03375): feature-learning
  dynamics under spurious correlations.
- Shalev-Shwartz & Ben-David (2014), *Understanding Machine Learning*:
  sample complexity.
- Xu, Zhao, Bengio & Sutskever (2020), ["A Theory of Usable Information
  Under Computational Constraints"](https://arxiv.org/abs/2002.10689):
  V-information.
- Voita & Titov (2020), ["Information-Theoretic Probing with Minimum
  Description Length"](https://arxiv.org/abs/2003.12298): prequential/online
  MDL.
- Sagawa, Koh, Hashimoto & Liang (2020), ["Distributionally Robust Neural
  Networks"](https://arxiv.org/abs/1911.08731): the Waterbirds dataset.

## Known limitations

- Single seed per configuration, so no error bars.
- The `p` grid is coarse (7 points).
- No learning-order-dynamics experiment: we only check final accuracy,
  not how reliance shifts across training steps.
- Waterbirds uses a small from-scratch CNN at low resolution rather than
  a pretrained backbone.
- The architecture-dependence experiment covers only 2 of the 6
  background families.
