#!/usr/bin/env bash
# Reproduces every experiment in this project, in order, writing all
# results to results/*.json and all figures to results/figures/*.png.
#
# Runtime: roughly 1.5-2 hours total on CPU (no GPU required -- the main
# model is 286K parameters). Waterbirds additionally needs internet access
# to download ~450MB of data (cached in results/waterbirds_cache.pt after
# the first run, gitignored, regeneratable at any time).
#
# Usage:
#   ./run_all.sh
set -euo pipefail

PY=.venv/bin/python
mkdir -p results

echo "=== 1. MDL reports ==="
$PY dataset.py report --n-samples 200 --save results/mdl_report.json
$PY dataset.py shape-levels --n-samples 200 --save results/shape_levels_mdl.json
$PY dataset.py bg-frequency --n-samples 100 --save results/bg_frequency_mdl.json

echo "=== 2. Sample complexity (background families + shape) ==="
$PY sample_complexity.py --features shape solid stripes checker gradient noise blobs \
    --save results/sample_complexity.json

echo "=== 3. Sample complexity (shape-complexity levels) ==="
$PY sample_complexity.py --features shape shape_simple shape_medium shape_complex \
    --save results/shape_level_sample_complexity.json

echo "=== 4. V-information (full model-capacity hierarchy) ==="
$PY v_information.py --features shape solid stripes checker gradient noise blobs \
    --models linear mlp local_cnn full_cnn --save results/v_information.json

echo "=== 5. Prequential MDL (background families + shape) ==="
$PY prequential_mdl.py --features shape solid stripes checker gradient noise blobs \
    --save results/prequential_mdl.json

echo "=== 6. Prequential MDL (shape-complexity levels) ==="
$PY prequential_mdl.py --features shape shape_simple shape_medium shape_complex \
    --save results/shape_level_prequential_mdl.json

echo "=== 7. p-sweeps: one per background family (full_cnn) ==="
for fam in solid checker stripes gradient noise blobs; do
    $PY dataset.py generate --p 0.0 0.5 0.7 0.8 0.9 0.95 1.0 \
        --n-train-per-class 400 --n-test-per-class 100 \
        --bg-family "$fam" --out "data_$fam" --seed 0
    $PY train.py --data "data_$fam" --p 0.0 0.5 0.7 0.8 0.9 0.95 1.0 --epochs 8 \
        --save "results/train_${fam}.json"
done

echo "=== 8. Architecture-dependence: mlp vs full_cnn on noise & checker ==="
for fam in noise checker; do
    $PY train.py --data "data_$fam" --model mlp --p 0.0 0.5 0.7 0.8 0.9 0.95 1.0 --epochs 8 \
        --save "results/train_${fam}_mlp.json"
done

echo "=== 9. Shape-complexity p-sweeps (paired with solid background) ==="
for level in simple medium complex; do
    $PY dataset.py generate --p 0.0 0.5 0.7 0.8 0.9 0.95 1.0 \
        --n-train-per-class 400 --n-test-per-class 100 \
        --bg-family solid --shape-level "$level" --out "data_shape_$level" --seed 0
    $PY train.py --data "data_shape_$level" --p 0.0 0.5 0.7 0.8 0.9 0.95 1.0 --epochs 8 \
        --save "results/train_shape_${level}.json"
done

echo "=== 10. Direct p_c prediction (leave-one-out regression) ==="
$PY predict_pc.py --threshold 0.5

echo "=== 11. Waterbirds real-data validation (downloads ~450MB on first run) ==="
$PY waterbirds_experiment.py cache
$PY waterbirds_experiment.py sample-complexity
$PY waterbirds_experiment.py prequential-mdl
$PY waterbirds_experiment.py p-sweep --p 0.5 0.7 0.8 0.9 0.95 1.0 \
    --n-train-per-class 300 --n-test-per-class 80

echo "=== 12. Regenerate all figures ==="
$PY plots.py

echo "=== Done. Cleaning up regeneratable synthetic image directories (data_*) ==="
rm -rf data_solid data_checker data_stripes data_gradient data_noise data_blobs \
       data_shape_simple data_shape_medium data_shape_complex

echo "All results are in results/*.json, all figures in results/figures/*.png"
