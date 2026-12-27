#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
umask 077
export PATH="$HOME/miniconda3/envs/mxai/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while tmux has-session -t fusion_search 2>/dev/null; do sleep 3; done
test "$(find results/revision/fusion_study -name drop.json |wc -l)" -eq 4
"${MXAI_PYTHON:-python}" -u -m mxai.fusion.fusion_adapt
