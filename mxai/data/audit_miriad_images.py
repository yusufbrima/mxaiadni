"""Verify MIRIAD raw MRI integrity and match records independently of diagnosis."""

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
from mxai.data.download_miriad import ROOT


def inspect(path):
    match = re.fullmatch(r"(miriad_\d+)_(.+)_([MF])_(\d+)_MR_(\d+)\.nii(?:\.gz)?", path.name)
    if not match:
        raise ValueError(f"Unrecognized filename {path.name}")
    subject, group, sex, visit, repeat = match.groups()
    mr = f"{subject}_{int(visit)}_MR_{int(repeat)}"
    img = nib.load(path)
    v = np.asarray(img.dataobj, dtype="<f4", order="C")
    if (
        v.ndim != 3
        or not np.isfinite(v).all()
        or v.max() <= v.min()
        or not np.isfinite(img.affine).all()
        or abs(np.linalg.det(img.affine[:3, :3])) < 1e-9
    ):
        raise ValueError(f"Invalid image {mr}")
    return {
        "MR ID": mr,
        "subject_id": subject,
        "file_group": group,
        "file_sex": sex,
        "visit": int(visit),
        "repeat": int(repeat),
        "path": str(path),
        "shape": str(v.shape),
        "orientation": "".join(nib.aff2axcodes(img.affine)),
        "spacing": ",".join(f"{n:.5f}" for n in img.header.get_zooms()),
        "voxel_sha256": hashlib.sha256(v).hexdigest(),
    }


def main():
    os.umask(0o077)
    paths = sorted((ROOT / "images").rglob("*.nii*"))
    assert len(paths) == 708, len(paths)
    with ThreadPoolExecutor(4) as pool:
        d = pd.DataFrame(pool.map(inspect, paths))
    m = pd.read_csv(
        ROOT / "MIRIAD_MR_Sessions_with_Clinical.csv",
        usecols=["MR ID", "Subject", "Group", "M/F", "Visit_ID", "Age", "MMSE"],
    )
    merged = d.merge(m, on="MR ID", how="outer", validate="one_to_one", indicator=True)
    print(merged._merge.value_counts(), pd.crosstab(merged.file_group, merged.Group))
    print(merged.groupby(["shape", "spacing", "orientation"]).size().head(12))
    print("Unique voxels", d.voxel_sha256.nunique())
    assert merged._merge.eq("both").all() and merged.subject_id.eq(merged.Subject).all()
    assert merged.file_sex.eq(merged["M/F"]).all()
    assert (
        merged.file_group.replace({"HC": "Control", "C": "Control", "CON": "Control"})
        .eq(merged.Group)
        .all()
    )
    assert merged.Visit_ID.eq(merged.subject_id + "_" + merged.visit.astype(str)).all()
    assert merged.groupby("voxel_sha256").subject_id.nunique().max() == 1
    merged["session"] = merged.Visit_ID
    merged["source_group"] = merged.Group
    merged["Group"] = merged.Group.map({"AD": "Dementia", "Control": "CN"})
    assert not merged.Group.isna().any()
    merged["cohort"] = "MIRIAD"
    merged["split"] = "external"
    merged["duplicate_voxels"] = merged.voxel_sha256.duplicated(keep=False)
    cols = list(d.columns) + [
        "cohort",
        "split",
        "session",
        "Group",
        "source_group",
        "Age",
        "MMSE",
        "duplicate_voxels",
    ]
    out = ROOT / "imaging_audit"
    out.mkdir(exist_ok=True)
    merged[cols].to_csv(out / "raw_manifest.csv", index=False)
    print(
        merged.groupby("Group").agg(
            scans=("path", "size"),
            participants=("subject_id", "nunique"),
            visits=("session", "nunique"),
            with_mmse=("MMSE", "count"),
        )
    )
    print("Baseline participants", merged[merged.visit == 1].subject_id.nunique())
    print("Matched visits", merged[merged.MMSE.notna()].session.nunique())


if __name__ == "__main__":
    main()
