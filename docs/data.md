# Data

None of the source data is redistributed in this repository. Everything comes
from the [Kidney Precision Medicine Project (KPMP)](https://www.kpmp.org/available-data),
which provides 10x Genomics Visium spatial gene expression together with the
paired whole-slide images, and is obtained directly from KPMP under their data
use terms.

[`cohort/aki.txt`](../cohort/aki.txt) and [`cohort/ckd.txt`](../cohort/ckd.txt)
list the 155 KPMP slide identifiers used in the paper (62 AKI, 93 CKD), one per
line. A slide identifier is the stem shared by the Visium `.h5ad`, the WSI and
the patch directory of that biopsy.

## Expected layout

```
$SECONDOE_DATA_DIR/            (default: ./data)
  st/<slide_id>.h5ad             Visium object: counts + obsm['spatial']
  wsi/<slide_id>.tif             whole-slide image
  patches/<slide_id>/<spot_id>.png
  dataset_spot_patch_gene.csv    spot table (built in step 1)
  features/<slide_id>.h5         UNI embeddings (built in step 2)

$SECONDOE_OUTPUT_DIR/          (default: ./outputs)
  folds/fold_XXXX.json           LOOCV splits
  scalers/scaler_fold_XXXX.json  per-fold marker mean/std (training slides only)
  checkpoints/...                regressor and MIL weights
  gene_vectors/fold_XXXX.h5      predicted marker vectors (second-order embeddings)
  results/...                    metrics of your own runs
```

`results/` at the repository root holds the published per-fold predictions and
is never written to by a run.

## Spot table schema

One row per Visium capture spot, produced by
[`preprocessing/build_spot_dataset.py`](../preprocessing/build_spot_dataset.py).

| Column | Meaning |
|---|---|
| `h5ad_file` | source Visium file name; the slide ID is its stem |
| `spot_id` | `<slide_id>-<barcode>`, and also the patch file name |
| `patch_path` | path of the patch centred on this spot |
| `size_patch` | patch side in level-0 pixels (112 or 224) |
| `X`, `Y` | spot centre in level-0 pixel coordinates |
| `analysis_status` | whether the spot lies in tissue |
| `counts_source` | where the raw counts were read from (`layers['counts']` or `X`) |
| `total_counts` | total UMI counts of the spot |
| `n_genes_by_counts` | number of genes with a non-zero count |
| `ATN_<GENE>_count` | raw count of an ATN-like marker (8 genes) |
| `ATN_<GENE>_log1pCP10K` | `log1p(count / total * 1e4)` — the regression target |
| `Fibrosis_<GENE>_count` | raw count of a fibrosis-like marker (12 genes) |
| `Fibrosis_<GENE>_log1pCP10K` | same normalisation, fibrosis panel |
| `ATN_n_detected`, `Fibrosis_n_detected` | markers of the panel detected in the spot |
| `ATN_all_zero`, `Fibrosis_all_zero` | whether the whole panel is zero |
| `ATN_like_score_scanpy`, `Fibrosis_like_score_scanpy` | scanpy `score_genes` module score, used only for the qualitative maps |

The pipeline itself consumes only `spot_id`, `slide_id` (derived from
`h5ad_file`), `total_counts`, `n_genes_by_counts` and the 20
`*_log1pCP10K` columns; `X`, `Y` and the module scores are used by
`scripts/make_figures.py`.

### Patch geometry

One patch per spot, centred on the spot, with the side set to the largest size
that tiles the spot grid without overlap — 112 or 224 level-0 pixels depending
on the scanning resolution of the slide. 112-pixel patches are upsampled to 224
by the UNI transform; 224-pixel patches are used unchanged. This gives a
one-to-one correspondence between MIL instances and expression profiles.

### Quality control

Spots with fewer than 1,000 total UMI counts, or with fewer than 5 markers
detected, are dropped when the regressor is trained and when the fold scalers
are estimated (`MIN_TOTAL_COUNTS`, `MIN_GENES_DETECTED` in
[`secondoe/config.py`](../secondoe/config.py)). Filtering is applied to the
supervision only: `scripts/predict_markers.py` predicts a marker vector for
every patch, since at deployment there is no expression measurement to filter
on, and the MIL bag therefore covers the whole tissue section.

## Derived HDF5 files

**UNI features**, one file per slide, written by `scripts/extract_features.py`:

```
data/features/<slide_id>.h5
  features   (N_spots, 1024) float32
  filenames  (N_spots,)      spot IDs, aligned row by row with `features`
```

**Second-order embeddings**, one file per fold, written by
`scripts/predict_markers.py`:

```
outputs/gene_vectors/fold_XXXX.h5
  attrs: fold_idx, genes
  <slide_id>/gene_vectors  (N_spots, 20) float32, panel order
  <slide_id>/spot_ids      (N_spots,)
```

Every fold has its own file because every fold has its own regressor: the
marker vectors of a slide differ across folds, and the fold that holds a slide
out is the only one whose predictions for it are out-of-sample.
