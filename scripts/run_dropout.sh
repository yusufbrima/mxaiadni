#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PATH="$HOME/miniconda3/envs/mxai/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$1" == external ]]; then exec "$HOME/.venvs/adni-bench/bin/python" -u -m mxai.dropout.dropout_external; fi
exec "${MXAI_PYTHON:-python}" -u -m "mxai.dropout.dropout_$1" "${@:2}"
