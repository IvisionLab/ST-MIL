# Reproducibility

## Important

- **Folds.** The LOOCV split is deterministic: one fold per slide, with the
  stratified 10% validation split of fold *i* drawn with seed `LOOCV_SEED + i`.
  Regenerating the folds on the same cohort always yields the same splits.
- **Normalisation.** Marker z-scores use the mean and standard deviation of the
  training slides of that fold only. Validation and test spots are transformed
  with the same statistics, never used to compute them.
- **Initialisation and data order.** Every training entry point calls
  `set_seed(base_seed + fold_idx)` before building the model, seeding Python,
  NumPy and PyTorch and putting cuDNN in deterministic mode.
- **Seeds.** The paper reports the mean ± std over the five seeds in
  `EXPERIMENT_SEEDS` = 123, 456, 789, 111, 999.

Exact bitwise reproduction still depends on hardware and library versions:
non-deterministic GPU kernel reductions and CUDA/cuDNN version differences can
move a metric in the third decimal. The experiments in the paper were run on a
single NVIDIA RTX 4090 with PyTorch 2.5.

## Scale of a full run

| Command | Model fits |
|---|---|
| `scripts/train_regressor.py` | 155 (one regressor per fold) |
| `scripts/train_mil.py --all-folds` | 155 per configuration |
| `scripts/run_all_seeds.sh` | 4,650 (6 configurations × 5 seeds × 155 folds) |
| `scripts/run_ablation_seeds.sh` | 4,650 (6 subsets × 5 seeds × 155 folds) |
| `scripts/shuffle_control.py --all-folds` | 775 regressors + 775 CLAM-MB fits |

The MIL fits are cheap — a bag holds a few hundred to a few thousand 20-d
instances — but the LOOCV loop is long; run one configuration per invocation and
aggregate afterwards. `scripts/predict_markers.py` and
`scripts/extract_features.py` skip work already on disk unless `--overwrite` is
passed.

## Hyperparameters

All of them live in [`secondoe/config.py`](../secondoe/config.py); nothing is
tuned per fold.

| | Regressor | ABMIL | CLAM-SB / CLAM-MB |
|---|---|---|---|
| Optimiser | AdamW | AdamW | AdamW |
| Learning rate | 1e-4 | 1e-4 | 2e-4 |
| Weight decay | 1e-5 | 1e-4 | 1e-5 |
| Schedule | cosine annealing | cosine annealing | cosine annealing |
| Max epochs | 100 | 100 | 100 |
| Early stopping | val Pearson, patience 10 | val loss, patience 10 | val loss, patience 10 |
| Batch | 512 spots | 1 slide bag | 1 slide bag |

The regressor is a 1024-512-256-128-20 MLP with BatchNorm, GELU and dropout 0.3
after each hidden layer, trained with `MSE + 0.5 * (1 - Pearson)`. CLAM uses the
official instance-level supervision with `k_sample = 8` and instance-loss weight
0.3. ABMIL is given a wider encoder for the 1024-d visual baseline
(hidden 256 / attention 128) than for the 20-d instance space (128 / 64).

## Verifying against the published run

The per-fold predictions of every configuration are committed under
[`results/`](../results). To recompute the paper tables without training
anything:

```bash
python scripts/aggregate_results.py --results-dir results/mil
python scripts/aggregate_ablation.py --results-dir results/ablation
```

Both scripts recompute all metrics from the stored per-fold predictions rather
than reading cached metric values, so the printed table is derived end to end
from the raw predictions.

`results/regression/summary.json` holds the per-slide, per-gene Pearson
correlations of the regression stage. `NaN` marks a fold in which that marker
was constant across the held-out slide's spots, so no correlation is defined;
aggregates ignore those entries.
