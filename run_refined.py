"""Re-run the six background families on a regular p grid (plus two reference points)."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from dataset import BACKGROUNDS, generate_dataset
from train import train_one

GRID = sorted([i / 10 for i in range(11)] + [1 / 3, 0.95])


def run_family(family, seed, threads, model, out):
    torch.set_num_threads(threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    with TemporaryDirectory(prefix=f'shortcuts-{family}-') as tmp:
        root = Path(tmp)
        generate_dataset(root, GRID, 400, 100, family, seed=seed)
        for p in GRID:
            # Same starting RNG state at each p, independent of grid order.
            torch.manual_seed(seed)
            test, conflict = train_one(root / f'p_{p:.2f}', model, 8, 32, 1e-3, device)
            rows.append({'p': p, 'test_acc': test, 'conflict_acc': conflict})
            print(f'{family:8s} p={p:.6f} conflict={conflict:.3f}', flush=True)
    (out / f'train_{family}.json').write_text(json.dumps({
        'model': model, 'epochs': 8, 'seed': seed,
        'n_train_per_class': 400, 'n_test_per_class': 100, 'device': device.type,
        'results': rows,
    }, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--jobs', type=int, default=1, help='parallel background families (CPU only)')
    parser.add_argument('--threads', type=int, default=2, help='CPU threads per worker')
    parser.add_argument('--model', default='full_cnn', choices=['linear', 'mlp', 'local_cnn', 'full_cnn'])
    parser.add_argument('--out', type=Path, default=None,
                        help="default: results/refined for full_cnn, results/refined_<model> otherwise")
    args = parser.parse_args()
    if args.jobs < 1 or args.threads < 1:
        parser.error('--jobs and --threads must be positive')
    if args.jobs > 1 and torch.cuda.is_available():
        parser.error('Use --jobs 1 on GPU.')
    out = args.out or Path('results/refined' if args.model == 'full_cnn' else f'results/refined_{args.model}')
    out.mkdir(parents=True, exist_ok=True)
    if args.jobs == 1:
        for family in BACKGROUNDS:
            run_family(family, args.seed, args.threads, args.model, out)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            tasks = [pool.submit(run_family, family, args.seed, args.threads, args.model, out)
                     for family in BACKGROUNDS]
            for task in tasks:
                task.result()


if __name__ == '__main__':
    main()
