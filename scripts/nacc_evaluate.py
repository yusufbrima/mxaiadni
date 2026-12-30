"""Locked 365-day external evaluation, one registered series per subject and scan day."""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from nacc_predict import classes, features, foundation, out, probs, root

from mxai.data import select_sessions as qc
from mxai.data.mri_audit import inspect
from mxai.evaluation.evaluation import evaluate_scans


def screen(d, folder):
    with ThreadPoolExecutor(3) as pool:
        records, thumbs = zip(*pool.map(inspect, d.processed_path))
    q = (
        d.rename(
            columns={k: "native_" + k for k in ["shape", "orientation", "bytes", "p01", "p99"]}
        )
        .reset_index(drop=True)
        .join(pd.DataFrame(records).drop(columns="processed_path"))
    )
    assert q.error.eq("").all()
    base = pd.read_csv(foundation / "audit.csv")
    refs = np.load(foundation / "previews.npy", mmap_mode="r")
    assert np.array_equal(base.qc_id, np.arange(len(refs)))
    miriad = pd.read_csv("/mnt/adni/MIRIAD/imaging_audit/qc.csv")
    with ThreadPoolExecutor(3) as pool:
        extra = list(pool.map(inspect, miriad.processed_path))
    assert all(rec["voxel_hash"] == h for (rec, _), h in zip(extra, miriad.voxel_hash))
    cols = ["subject_id", "session", "voxel_hash"]
    allq = pd.concat([q[cols], base[cols], miriad[cols]], ignore_index=True)
    allq.to_csv(folder / "duplicate_index.csv", index=False)
    thumbs = np.stack(thumbs)
    qc.OUT = folder
    qc.correlations(allq, np.concatenate([thumbs, refs, np.stack([t for _, t in extra])]))
    q["template_r"] = allq.template_r.iloc[: len(q)]
    q["near_cross_subject"] = allq.near_cross_subject.iloc[: len(q)]
    q["max_face"] = [
        max((abs(np.take(v, j, axis=i) - bg) > 0.1 * sd).mean() for i in range(3) for j in (0, -1))
        for v, bg, sd in zip(thumbs, q.background, q.sd)
    ]
    shared = allq.groupby("voxel_hash").subject_id.transform("nunique").gt(1).iloc[: len(q)]
    q["decision"] = np.select(
        [
            q.affine.ne(base.loc[base.split.eq("train"), "affine"].mode().iloc[0]),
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
    selected = unique.drop_duplicates("session")
    q.loc[passed.index, "decision"] = "duplicate"
    q.loc[unique.index, "decision"] = "same_day_alternative"
    q.loc[selected.index, "decision"] = "selected"
    q.to_csv(folder / "audit.csv", index=False)
    print(q.decision.value_counts())
    qc.montage(q.loc[selected.index].nsmallest(16, "template_r"), thumbs, folder / "lowest.png")
    return q.loc[selected.index].sort_values(["subject_id", "study_date"])


def report(x, folder, draws):
    clf = joblib.load(out / "adni_stack.joblib")
    paired = x.dropna(subset=features)
    runs = [
        ("mri_all", x, x[probs].to_numpy()),
        ("mri_paired", paired, paired[probs].to_numpy()),
        ("multimodal", paired, clf.predict_proba(paired[probs + features])),
    ]
    results = []
    for name, frame, p in runs:
        if not len(frame):
            raise ValueError("empty cohort")
        y = pd.Index(classes).get_indexer(frame.Group)
        path = folder / f"{name}_results.csv"
        results.append(
            evaluate_scans(
                frame, "subject_id", classes, y, p.argmax(1), p, name, path, n_bootstrap=draws
            )
        )
        file = folder / f"{name}_predictions.csv"
        pred = pd.read_csv(file)
        pred.insert(0, "image", frame.image.values)
        pred.to_csv(file, index=False)
    pd.concat(results).to_csv(folder / "summary.csv", index=False)
    print("Evaluation complete", len(x), len(paired))


def main():
    os.umask(0o077)
    assert root.parents[1].is_mount()
    d = pd.read_csv(root / "manifests/harmonized_labeled.csv")
    assert len(d) == 7692 and d.image.is_unique and d.days_visit_minus_scan.abs().max() <= 365
    d["Female"] = d.Sex.map({"Male": 0, "Female": 1})
    d["subject_id"] = d.NACCID
    d["cohort"] = "NACC"
    d["session"] = d.NACCID + "_" + d.study_date
    d["processed_path"] = d.image.map(lambda i: str(root / "processed_gpu" / (i + ".nii")))
    smoke = "--smoke" in sys.argv
    folder = out / "pilot" if smoke else out
    folder.mkdir(exist_ok=True)
    while True:
        p = pd.read_csv(out / "mri_gpu.csv")
        if smoke or len(p) == len(d):
            break
        states = pd.read_csv(
            root / "processing_gpu.tsv", sep="\t", names=["image", "status"]
        ).drop_duplicates("image", keep="last")
        if set(states.image) == set(d.image):
            failures = states[states.status.str.startswith("error", na=False)]
            if set(d.image) - set(p.image) == set(failures.image):
                if not failures.status.str.contains(
                    "ImageRegistrationMethod_Execute", regex=False
                ).all():
                    raise RuntimeError("Unexpected preprocessing error; inspect processing_gpu.tsv")
                failures.to_csv(folder / "registration_failures.csv", index=False)
                break
        print(
            time.strftime("%F %T"), "waiting for GPU predictions", len(p), "/", len(d), flush=True
        )
        time.sleep(120)
    merged = d.merge(p, on="image", validate="1:1")
    assert len(merged) == len(p)
    selected = screen(merged, folder)
    selected.to_csv(folder / "mri_cohort.csv", index=False)
    selected.dropna(subset=features).to_csv(folder / "multimodal_cohort.csv", index=False)
    if not smoke or set(selected.dropna(subset=features).Group) == set(classes):
        report(selected, folder, 5 if smoke else 1000)


if __name__ == "__main__":
    main()
