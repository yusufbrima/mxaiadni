#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."
SCRIPT="mxai.training.multimodal_trainer"

echo "============================================================"
echo "Running all ADNI multimodal experiments"
echo "============================================================"

declare -a EXPERIMENTS=(
    "0:Multiclass (CN vs MCI vs AD)"
    "1:CN vs AD"
    "2:CN vs MCI"
    "3:MCI vs AD"
)

for exp in "${EXPERIMENTS[@]}"; do
    IFS=":" read -r id name <<< "$exp"

    echo
    echo "============================================================"
    echo "Experiment $id - $name"
    echo "============================================================"

    python -m "$SCRIPT" --experiment "$id"

    echo "✓ Finished Experiment $id"
done

echo
echo "============================================================"
echo "All experiments completed successfully."
echo "============================================================"
