#!/usr/bin/env bash
# Marker-panel ablation with CLAM-MB over the five experiment seeds.
# Aggregate with: python scripts/aggregate_ablation.py --save-csv
set -euo pipefail

SEEDS=(123 456 789 111 999)

for SEED in "${SEEDS[@]}"; do
    echo "=========================================================="
    echo "Ablation seed ${SEED} (CLAM-MB)"
    echo "=========================================================="
    python scripts/ablation_genes.py --all-subsets --seed "${SEED}" --variant mb
done

echo
echo "Done. Run: python scripts/aggregate_ablation.py --save-csv"
