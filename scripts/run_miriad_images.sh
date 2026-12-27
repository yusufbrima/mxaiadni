#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ -z "${MIRIAD_ROOT:-}" ]]; then mountpoint -q /mnt/adni; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mxai="${MXAI_PYTHON:-python}"
proc="${MXAI_PREPROCESS_PYTHON:-$mxai}"
"$mxai" -u -m mxai.data.audit_miriad_images
"$proc" -u -m mxai.data.preprocess_miriad --pilot
"$mxai" - <<'PY'
from mxai.data.download_miriad import ROOT
from mxai.data.mri_audit import OUT,inspect
from mxai.data.select_sessions import template
import numpy as np
import pandas as pd
d=pd.read_csv(OUT/'audit.csv',usecols=['split','affine'])
affine=d.loc[d.split=='train','affine'].mode().iloc[0]
first=pd.read_csv(ROOT/'imaging_audit/raw_manifest.csv').sort_values(['visit','repeat','subject_id']).head(4)
for key in first['MR ID']:
    record,thumb=inspect(str(ROOT/'processed'/(key+'.nii')))
    assert not record['error'] and record['affine']==affine
    print("Pilot template correlation",round(np.corrcoef(template(),thumb.ravel())[0,1],3))
PY
"$proc" -u -m mxai.data.preprocess_miriad
"$mxai" -u -m mxai.data.qc_miriad
