#!/usr/bin/env bash
# Full MIL benchmark: three aggregators x two instance spaces x five seeds.
# Results land in outputs/results/mil/seed_<SEED>/; aggregate them with
#   python scripts/aggregate_results.py
set -euo pipefail

SEEDS=(123 456 789 111 999)
MODES=(
    abmil_visual
    abmil_genes
    clam_sb_visual
    clam_sb_genes
    clam_mb_visual
    clam_mb_genes
)

for SEED in "${SEEDS[@]}"; do
    echo "=========================================================="
    echo "Seed ${SEED}"
    echo "=========================================================="
    for MODE in "${MODES[@]}"; do
        echo "  ${MODE}"
        python scripts/train_mil.py --all-folds --mode "${MODE}" --seed "${SEED}"
    done
done

echo
echo "Done. Run: python scripts/aggregate_results.py"
