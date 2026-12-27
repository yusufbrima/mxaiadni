"""CPU-only application of the existing ADNI pipeline to audited MIRIAD scans."""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[k] = "1"
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2",
    TF_NUM_INTRAOP_THREADS="2",
    TF_CPP_MIN_LOG_LEVEL="2",
)
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import csv
import time
import sys
from mxai.data.download_miriad import ROOT

OUT = ROOT / "processed"


def process(row):
    import mxai.data.adni_preprocess as pre
    from mxai.config import DATA_DIR

    start = time.monotonic()
    dest = OUT / (row["MR ID"] + ".nii")
    if dest.is_file():
        return "cached"
    temp = dest.with_suffix(".partial.nii")
    corrected, _ = pre.n4_bias_field_correction(row["path"])
    stripped = pre.skull_strip(corrected)
    registered = pre.registration(stripped, str(DATA_DIR / "mni152.nii.gz"), seed=42)
    final = pre.resize_image(pre.normalize_zscore(registered), (128, 128, 128))
    vox = pre.sitk.GetArrayViewFromImage(final)
    if vox.shape != (128,) * 3 or not np.isfinite(vox).all() or vox.std() < 1e-6:
        raise ValueError("Invalid processed MRI")
    pre.sitk.WriteImage(final, str(temp))
    temp.replace(dest)
    return f"{time.monotonic() - start:.1f}s"


if __name__ == "__main__":
    os.umask(0o077)
    if not os.environ.get("MIRIAD_ROOT"):
        assert ROOT.parent.is_mount()
    OUT.mkdir(exist_ok=True)
    with (ROOT / "imaging_audit/raw_manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 708 and all(r["split"] == "external" for r in rows)
    rows.sort(key=lambda r: (int(r["visit"]), int(r["repeat"]), r["subject_id"]))
    if "--pilot" in sys.argv:
        rows = rows[:4]
    with ProcessPoolExecutor(4) as pool:
        for i, result in enumerate(pool.map(process, rows), 1):
            print(i, len(rows), result, time.strftime("%T"), flush=True)
