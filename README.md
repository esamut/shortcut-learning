# Which Notion of Complexity Governs Shortcut Learning?

Can the difficulty of learning a background cue tell us when a classifier
will rely on it? We compare four measures on synthetic shape-on-background
images, then vary the foreground difficulty and run a separate correlation
sweep on Waterbirds. The main CNN has about 286K parameters and can be
trained on a CPU.

![6 background families x 3 shape classes, matched correlation (p=1).](samples/background_families.png)

Each row shows one background family and each column one shape class.
For the foreground experiment, we replace the default shapes with sets of
polygons (`--shape-level simple/medium/complex`):

![Shape-complexity levels: simple (triangle/square/pentagon), medium (pentagon/heptagon/nonagon), complex (nonagon/12-gon/16-gon, nearly indistinguishable).](samples/shape_complexity_levels.png)

Waterbirds has four groups: landbirds and waterbirds, each photographed
on land and water backgrounds.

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

## Synthetic setup

The label is the foreground shape. With probability `p`, the background
class matches the shape class; otherwise it is drawn uniformly from the
two other classes. At `p=0` the background always disagrees and still
rules out one class. Independence occurs at `p=1/3`, which we did not
sample. For each `p`, we train a new model and evaluate it both on a test
set with the same match probability and on a conflict set where the
background always disagrees.

We define `p_c` by linearly interpolating the first downward crossing of
50% conflict accuracy. This is a cutoff for comparing curves, not a
measurement of which feature the model used on a given image.

## The four complexity measures

- **Raw MDL** (`dataset.py`). Image size in bits after `zlib` compression
  of the RGB pixel bytes. It does not use the labels or a trained model.
- **Sample complexity** (`sample_complexity.py`). The smallest tested
  number of examples per class at which the CNN reaches 90% test accuracy
  given the isolated feature.
- **V-information** (`v_information.py`; Xu et al. 2020). The reduction
  in held-out log loss, in bits per example, when a model sees the feature
  instead of a blank input. We estimate it with four observers:
  `linear`, a downsampled `mlp`, a central-patch `local_cnn`, and `full_cnn`.
- **Prequential MDL** (`prequential_mdl.py`; Voita & Titov 2020). The
  cost of encoding the labels when the images are already known. The
  first block uses a uniform code. For each later block, train on the
  preceding examples and sum the negative log probabilities of the
  new labels, in bits.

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
- `predict_pc.py` interpolates `p_c` and fits a separate linear model
  for each measure, holding out one background family at a time.
- `waterbirds_experiment.py` is an exploratory check on Waterbirds
  (Sagawa et al., 2020). It compares prediction of bird type and
  background place from full photos, not from isolated features. The
  correlation sweep samples the four groups separately from the source
  train and test splits, with replacement within each split. Downloads
  the dataset via a HuggingFace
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
# Generate and evaluate the solid-background sweep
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

## Synthetic results

![Conflict accuracy by match probability for the six background families.](results/figures/p_sweep.png)

A noise background takes about 87,000 bits to compress, versus 287 bits
for a solid background. Yet the CNN reaches 90% accuracy on either cue
with two examples per class when the background is shown alone. The
same accuracy threshold takes 200 examples per class for shapes alone
and for `blobs`, versus 2–10 for the other backgrounds. At `p=1`,
`blobs` retains 41.7% conflict accuracy, higher than the other five
families but still below the 50% cutoff.

### Predicting the crossing

For each background family, we fit a regression on the other five and
predict its `p_c`. The baseline ignores the complexity measure and
predicts the mean `p_c` of those five families.

| Predictor | Leave-one-out RMSE |
|-----------|-------------------:|
| CNN V-information | 0.104 |
| Mean of the other families | 0.129 |
| Log prequential MDL | 0.132 |
| Log compressed image size | 0.180 |
| Log sample complexity | 0.272 |

V-information is the only measure to beat the mean baseline at the 50%
cutoff. Repeating the calculation at 60% or 70% puts all four measures
behind the baseline. With six families and one seed per configuration,
we do not have a reliable ranking across cutoffs.

![Leave-one-out predictions against interpolated p_c at the 50% cutoff.](results/figures/predict_pc.png)

### Changing the model and the foreground

For noise at `p=1`, conflict accuracy was 0% for the CNN and 56.7% for
the downsampled MLP. The corresponding noise probes gave about 1.59 and
0.05 bits per example of V-information. Both models scored below 1% on
checker conflicts at `p=1`, although their curves differed at lower
match probabilities. The model swap also changes input resolution, so
it does not isolate the effect of convolutions.

![CNN and downsampled MLP conflict accuracy for noise and checker backgrounds.](results/figures/architecture_comparison.png)

With the solid background held fixed, the medium and complex polygon
sets had lower conflict accuracy than the simple set at every tested
`p`. Their isolated-foreground prequential code lengths were about
1,115, 1,511, and 2,138 bits from simple to complex; the compressed
image sizes changed little. The medium and complex curves were already
below 50% at the first sampled point, so they do not give a downward
crossing to interpolate.

## Waterbirds

We draw training images from the source train split and evaluation
images from the source test split, with replacement within each split.
The same held-out conflict sample is used throughout the sweep. From
`p=0.5` to `p=1`, bird classification accuracy on that sample fell from
61.9% to 21.3%. At `p=1`, accuracy on the matching test sample was 87.5%.

In a separate probe using whole photos, the prequential code was shorter
for background place than for bird type (437 vs. 506 bits). At the
largest training budget (800 photos), test accuracy was 84.0% for place
and 64.4% for bird type. Neither task reached 90%, so the sample
complexity cutoff did not distinguish them. These are tests of attribute
prediction from whole photos, not from isolated pixels of birds or
backgrounds. The sweep tests for reliance on the background association;
it does not test the synthetic `p_c` predictor.

![Waterbirds learning curves and held-out conflict accuracy under the source-split protocol.](results/figures/waterbirds.png)

To rerun Waterbirds on its own:

```bash
.venv/bin/python waterbirds_experiment.py cache
.venv/bin/python waterbirds_experiment.py sample-complexity
.venv/bin/python waterbirds_experiment.py prequential-mdl
.venv/bin/python waterbirds_experiment.py p-sweep --p 0.5 0.7 0.8 0.9 0.95 1.0 \
    --n-train-per-class 300 --n-test-per-class 80
```

The current JSONs are marked `"protocol": "source-split-v1"`. Older
caches lack the split boundary and must be rebuilt. Older sweeps sampled
train and test images from the same pool and should not be used as
held-out results. The sample-complexity probe uses the source test split;
the prequential probe codes successive blocks within the source train
split. In both probes, `N` means `2*N` total training photos, without
stratifying by label.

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
- Xu, Zhao, Song, Stewart & Ermon (2020), ["A Theory of Usable Information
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
