#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"${MXAI_PYTHON:-python}" -m mxai.data.reconcile_diagnoses
"${MXAI_PYTHON:-python}" -m mxai.data.align_clinical
"${MXAI_PYTHON:-python}" -m mxai.data.mri_audit
"${MXAI_PYTHON:-python}" -m mxai.data.select_sessions
"${MXAI_PYTHON:-python}" -m mxai.data.build_foundation
"${MXAI_PYTHON:-python}" -m mxai.data.report_foundation
"${MXAI_PYTHON:-python}" -m unittest tests.test_diagnoses tests.test_foundation
(cd results/revision/foundation && sha256sum --check --quiet SHA256SUMS)
