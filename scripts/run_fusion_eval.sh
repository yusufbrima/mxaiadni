#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TABPFN_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1
while tmux has-session -t fusion_adapt 2>/dev/null; do sleep 3; done
test -s results/revision/fusion_study/lock.json
~/.venvs/adni-bench/bin/python -u -m mxai.fusion.fusion_evaluate
