"""Plot the refined synthetic grid and its leave-one-family-out prediction errors."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FAMILIES = ['solid', 'gradient', 'stripes', 'checker', 'noise', 'blobs']
CUTOFFS = (0.5, 0.6, 0.7)
MEASURES = {
    'V-info (full_cnn)': 'CNN V-information',
    'log2(prequential MDL)': 'Prequential MDL',
    'log2(raw MDL)': 'Raw MDL',
    'log2(N*)': 'Sample complexity',
}


def read(path):
    return json.loads(path.read_text())


def plot_curves(root, fits):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), sharex=True, sharey=True,
                             layout='constrained')
    for family, ax in zip(FAMILIES, axes.flat):
        rows = read(root / f'train_{family}.json')['results']
        ax.axvline(1 / 3, color='#737373', lw=1, ls=':', label='Independence')
        for cutoff, color in [(0.5, '#a74703'), (0.7, '#78388c')]:
            ax.axhline(cutoff, color=color, lw=1, ls='--', label=f'{cutoff:.0%} cutoff')
            crossing = fits[cutoff]['pcs'][family]
            if crossing is not None:
                ax.plot(crossing, cutoff, marker='D', ms=5, color=color, zorder=4)
        ax.plot([r['p'] for r in rows], [r['conflict_acc'] for r in rows],
                color='#1b6484', marker='o', ms=3.5, lw=1.7, label='Measured accuracy')
        ax.set_title(family.capitalize(), loc='left', weight='bold')
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, .2, .4, .6, .8, 1],
               yticks=[0, .25, .5, .75, 1])
        ax.spines[['top', 'right']].set_visible(False)
    fig.supxlabel('Training match probability  p')
    fig.supylabel('Conflict accuracy')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncols=4, frameon=False)
    fig.savefig(root / 'conflict_curves.png', dpi=180)
    plt.close(fig)


def plot_errors(root, fits):
    max_error = max(max(f['baseline']['rmse'], *(m['rmse'] for m in f['measures'].values()))
                    for f in fits.values())
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharex=True, sharey=True, layout='constrained')
    for ax, (cutoff, f) in zip(axes, fits.items()):
        baseline = f['baseline']['rmse']
        values = [f['measures'][key]['rmse'] for key in MEASURES]
        ax.axvline(baseline, color='#555555', ls='--', lw=1.4)
        for i, value in enumerate(values):
            ax.hlines(i, 0, value, color='#d4d4d4', lw=1)
            ax.scatter(value, i, color='#12816b' if value < baseline else '#245e84', zorder=3)
        ax.set_title(f'{cutoff:.0%} cutoff\nMean baseline: {baseline:.3f}', fontsize=11)
        ax.set_xlim(0, max_error * 1.13)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(MEASURES)), list(MEASURES.values()))
    axes[0].invert_yaxis()
    fig.supxlabel('Prediction RMSE (lower is better)')
    fig.savefig(root / 'prediction_errors.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/refined'))
    root = parser.parse_args().results
    fits = {cutoff: read(root / f'predict_pc_{cutoff:.1f}.json') for cutoff in CUTOFFS}
    plot_curves(root, fits)
    plot_errors(root, fits)


if __name__ == '__main__':
    main()
