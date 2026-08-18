# 2ndOE-MIL

**Second-Order Embedding-Based MIL with Spatial Transcriptomic Supervision for Nephropathology Diagnosis**

Reference implementation of 2ndOE-MIL, a multiple instance learning (MIL)
framework that classifies renal biopsies as acute kidney injury (AKI) or
chronic kidney disease (CKD) from histology alone, using spatial
transcriptomics (ST) only as training-time supervision.

Each spot-aligned histology patch is encoded by a frozen [UNI](https://huggingface.co/MahmoodLab/UNI)
ViT-L backbone into a 1024-d visual embedding `v_ij`. An MLP regressor,
supervised by the measured expression of a curated 20-marker panel, maps that
embedding to a marker vector `ĝ_ij = r_φ(v_ij)` spanning 8 ATN-like injury and
12 fibrosis-like remodelling genes. This **second-order embedding** is the sole
instance feature given to the MIL aggregator, which pools it into a slide
representation `h_i = Σ_j α_ij ĝ_ij` for binary classification.

Because the ST supervision is confined to training, deployment needs only a
whole-slide image — no per-case sequencing.

## Results

Slide-level leave-one-out cross-validation over 155 WSIs (62 AKI, 93 CKD),
mean ± std over five seeds. `Image` is the morphology-only baseline (1024-d UNI
features as instances); `2ndOE` is the proposed 20-d instance space.

| Architecture | Input | F1-AKI | F1-CKD | Macro-F1 | AUROC |
|---|---|---|---|---|---|
| ABMIL   | Image | 0.638 ± 0.028 | 0.804 ± 0.012 | 0.721 ± 0.020 | 0.798 ± 0.017 |
| ABMIL   | 2ndOE | 0.752 ± 0.007 | 0.852 ± 0.004 | 0.802 ± 0.005 | 0.832 ± 0.003 |
| CLAM-SB | Image | 0.638 ± 0.039 | 0.791 ± 0.012 | 0.715 ± 0.025 | 0.782 ± 0.009 |
| CLAM-SB | 2ndOE | 0.761 ± 0.014 | 0.861 ± 0.009 | 0.811 ± 0.011 | 0.829 ± 0.013 |
| CLAM-MB | Image | 0.669 ± 0.011 | 0.807 ± 0.008 | 0.738 ± 0.010 | 0.788 ± 0.011 |
| **CLAM-MB** | **2ndOE** | **0.767 ± 0.017** | **0.864 ± 0.010** | **0.816 ± 0.013** | **0.845 ± 0.012** |

The per-fold predictions behind every cell are in [`results/`](results/) and the
table is regenerated from them with:

```bash
python scripts/aggregate_results.py --results-dir results/mil
```

**Shuffled-target control.** Permuting the marker targets across training spots
— preserving the 20-d bottleneck and the target marginals while destroying the
image–expression correspondence — collapses CLAM-MB to chance
(AUROC 0.470 ± 0.039), well below the morphology-only baseline (0.788). The
gain therefore comes from the transcriptomic supervision, not from compression.

## Installation

```bash
git clone github.com/IvisionLab/ST-MIL.git
cd ST-MIL
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install git+https://github.com/oval-group/smooth-topk.git   # CLAM instance loss
```

CLAM is a separate GPL-3.0 project and is not vendored here. Clone it once:

```bash
git clone https://github.com/mahmoodlab/CLAM.git external/CLAM
```

or point `CLAM_REPO_PATH` at an existing clone. UNI weights are gated: request
access on Hugging Face and run `huggingface-cli login` before extracting
features.

Optional extras for data preparation and figures (scanpy, anndata, openslide):

```bash
pip install -e ".[preprocessing]"
```

## Data

Neither the images nor the expression data are redistributed here. All source
data comes from the [Kidney Precision Medicine Project](https://www.kpmp.org/available-data)
(10x Visium spatial gene expression with paired WSIs) and is obtained directly
from KPMP under their data use terms. [`cohort/`](cohort/) lists the 155 KPMP
slide identifiers used, one per line, split by diagnosis.

[`docs/data.md`](docs/data.md) describes the expected directory layout, the
schema of the spot table, and how to rebuild it from the KPMP files.

Paths are configured by environment variable, so nothing needs editing:

```bash
export SECONDOE_DATA_DIR=/path/to/data      # inputs
export SECONDOE_OUTPUT_DIR=/path/to/outputs # run artefacts
export SECONDOE_WSI_DIR=/path/to/wsi        # whole-slide images (figures only)
export CLAM_REPO_PATH=/path/to/CLAM
```

## Pipeline

```bash
# 1. Spot table + spot-aligned patches from the KPMP Visium files
python preprocessing/build_spot_dataset.py \
    --h5ad-dir data/st --wsi-dir data/wsi \
    --patches-dir data/patches --out-csv data/dataset_spot_patch_gene.csv

# 2. Encode every patch with the frozen UNI backbone
python scripts/extract_features.py

# 3. LOOCV folds and fold-specific z-score scalers (training slides only)
python scripts/prepare_folds.py

# 4. Train the gene regressor, one model per fold
python scripts/train_regressor.py

# 5. Predict the marker vectors used as MIL instances
python scripts/predict_markers.py --all-folds

# 6. Slide-level classification
python scripts/train_mil.py --all-folds --mode clam_mb_genes --seed 123
```

Steps 1–2 need a GPU-hour scale run over the whole cohort; steps 4–6 are LOOCV
loops over 155 folds. Full benchmark (3 aggregators × 2 instance spaces ×
5 seeds) and the marker-panel ablation:

```bash
bash scripts/run_all_seeds.sh        # then: python scripts/aggregate_results.py
bash scripts/run_ablation_seeds.sh   # then: python scripts/aggregate_ablation.py
python scripts/shuffle_control.py --all-folds
```

Attention and marker maps (Fig. 3):

```bash
python scripts/make_figures.py --aki-slide <SLIDE_ID> --ckd-slide <SLIDE_ID>
```

See [`docs/reproducibility.md`](docs/reproducibility.md) for seeds, runtimes and
what determinism to expect.

```bash
pytest
```

It covers the fold construction (disjoint splits, no test slide in training),
the leakage-free scaler, the regression loss, the marker prediction and the
ABMIL training loop, and checks that a missing CLAM clone fails with an
actionable message.

## Repository layout

```
secondoe/            library
  config.py            paths, marker panel, hyperparameters
  data/                cohort labels, spot table, LOOCV folds and scalers
  features/            UNI patch encoder
  regression/          gene regressor: model, loss, training, inference
  mil/                 ABMIL, CLAM wrappers, bag datasets, evaluation
scripts/             command-line entry points, one per pipeline stage
preprocessing/       KPMP Visium -> spot table and spot-aligned patches
tests/               synthetic-cohort smoke tests, no data required
cohort/              the 155 slide IDs, by diagnosis
results/             per-fold predictions behind every number in the paper
docs/                data schema and reproducibility notes
```

## Authors

Grinaldo Lopes de Oliveira, Márcio dos Santos Júnior, Thiago Santos Vieira and
Luciano Oliveira — [Intelligent Vision Research Lab](https://ivisionlab.ufba.br/),
Institute of Computing, Federal University of Bahia. Luciano Oliveira is also
with the Structural and Molecular Pathology Lab, Gonçalo Moniz Institute,
Oswaldo Cruz Foundation.

## Citation

```bibtex
@inproceedings{oliveira2026secondorder,
  title     = {Second-Order Embedding-Based {MIL} with Spatial Transcriptomic
               Supervision for Nephropathology Diagnosis},
  author    = {Grinaldo Lopes de Oliveira and M{\'a}rcio dos Santos J{\'u}nior and
               Thiago Santos Vieira and Luciano Oliveira},
  booktitle = {Proceedings of the Conference on Graphics, Patterns and Images (SIBGRAPI)},
  year      = {2026}
}
```

## License and acknowledgements

Released under the GNU General Public License v3.0 (see [LICENSE](LICENSE)),
matching [CLAM](https://github.com/mahmoodlab/CLAM), whose CLAM-SB/CLAM-MB
implementation this code imports at runtime.

This work builds on [CLAM](https://github.com/mahmoodlab/CLAM) (Lu et al.,
*Nat. Biomed. Eng.* 2021), [ABMIL](https://proceedings.mlr.press/v80/ilse18a.html)
(Ilse et al., ICML 2018), [UNI](https://www.nature.com/articles/s41591-024-02857-3)
(Chen et al., *Nat. Med.* 2024), and data from the
[Kidney Precision Medicine Project](https://www.kpmp.org/).
