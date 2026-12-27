#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PATH="$HOME/miniconda3/envs/mxai/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
name="$1"
shift
exec "${MXAI_PYTHON:-python}" -u -m "mxai.intermediate.intermediate_${name}" "$@"
