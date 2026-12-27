#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m mxai.data.reconcile_diagnoses
python -m mxai.data.align_clinical
python -m mxai.data.mri_audit
python -m mxai.data.select_sessions
python -m mxai.data.build_foundation
python -m mxai.data.report_foundation
python -m unittest tests.test_diagnoses tests.test_foundation
(cd results/revision/foundation && sha256sum --check --quiet SHA256SUMS)
