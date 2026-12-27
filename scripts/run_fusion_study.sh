#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PATH="$HOME/miniconda3/envs/mxai/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in search dropout; do
    jobs=()
    for task in CN_MCI_Dementia CN_Dementia CN_MCI MCI_Dementia; do
        "${MXAI_PYTHON:-python}" -u -m mxai.fusion.fusion_search "$task" "$stage" &
        jobs+=("$!")
    done
    for id in "${jobs[@]}"; do wait "$id"; done
done
