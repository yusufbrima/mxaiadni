"""Apply original QC rules and retain one MRI per MIRIAD visit."""

from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np
import pandas as pd
from mxai.data.download_miriad import ROOT
import mxai.data.select_sessions as qc
from mxai.data.mri_audit import inspect, OUT as FOUNDATION


def main():
    os.umask(0o077)
    folder = ROOT / "imaging_audit"
    raw = pd.read_csv(folder / "raw_manifest.csv")
    paths = [str(ROOT / "processed" / (mr + ".nii")) for mr in raw["MR ID"]]
    with ThreadPoolExecutor(4) as pool:
        info, thumbs = zip(*pool.map(inspect, paths))
    q = pd.concat([raw, pd.DataFrame(info)], axis=1)
    assert len(q) == 708 and q.error.eq("").all()
    reference = pd.read_csv(FOUNDATION / "audit.csv", usecols=["split", "affine", "voxel_hash"])
    affine = reference.loc[reference.split == "train", "affine"].mode().iloc[0]
    thumbs = np.stack(thumbs)
    qc.OUT = folder
    qc.correlations(q, thumbs)
    q["max_face"] = [
        max((abs(np.take(v, j, axis=i) - bg) > 0.1 * sd).mean() for i in range(3) for j in (0, -1))
        for v, bg, sd in zip(thumbs, q.background, q.sd)
    ]
    shared = q.groupby("voxel_hash").subject_id.transform("nunique").gt(1) | q.voxel_hash.isin(
        reference.voxel_hash
    )
    q["decision"] = np.select(
        [
            q.affine.ne(affine),
            shared,
            q.near_cross_subject,
            ~q.coverage.between(0.15, 0.75),
            q.edge.gt(0.15) | q.max_face.gt(0.30),
            q.center_offset.gt(16),
            q.template_r.lt(0.5),
            ~q.sd.between(0.75, 1.25) | q["mean"].abs().gt(0.25),
        ],
        [
            "geometry",
            "shared_image",
            "near_cross_subject",
            "coverage",
            "border",
            "off_center",
            "low_registration",
            "intensity",
        ],
        default="pass",
    )
    passed = q[q.decision.eq("pass")].sort_values(
        ["template_r", "edge", "processed_path"], ascending=[False, True, True]
    )
    unique = passed.drop_duplicates("voxel_hash")
    chosen = unique.drop_duplicates("session")
    q.loc[passed.index, "decision"] = "duplicate"
    q.loc[unique.index, "decision"] = "session_alternative"
    q.loc[chosen.index, "decision"] = "selected"
    q.to_csv(folder / "qc.csv", index=False)
    qc.montage(q.nsmallest(16, "template_r"), thumbs, folder / "lowest.png")
    chosen = q.loc[chosen.index].sort_values(["subject_id", "visit"])
    assert chosen.session.is_unique and len(chosen)
    chosen.to_csv(folder / "vision_visits.csv", index=False)
    chosen[chosen.visit == 1].to_csv(folder / "vision_baseline.csv", index=False)
    clinical = pd.read_csv(ROOT / "tabular/longitudinal.csv")
    paired = chosen[["subject_id", "session", "Group", "processed_path"]].merge(
        clinical, on=["subject_id", "session", "Group"], validate="one_to_one"
    )
    paired.to_csv(folder / "multimodal_visits.csv", index=False)
    paired[paired.visit == 1].to_csv(folder / "multimodal_baseline.csv", index=False)
    print(q.decision.value_counts(), len(chosen), len(paired))


if __name__ == "__main__":
    main()
