"""Inventory eligible matched MRI pairs for subsequent explanation reproducibility analysis."""

import os
from pathlib import Path
import pandas as pd
from mxai.config import RESULTS_DIR

ROOT = RESULTS_DIR / "revision" / "foundation"
OUT = ROOT.parent / "explanation_design"
MIRIAD = Path("/mnt/adni/MIRIAD/imaging_audit")


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    manifest = pd.read_csv(ROOT / "manifest.csv")
    audit = pd.read_csv(ROOT / "audit.csv", low_memory=False)
    mir = pd.read_csv(MIRIAD / "qc.csv")
    pairs = []
    for cohort, split in [("ADNI", "test"), ("OASIS3", "external"), ("MIRIAD", "external")]:
        if cohort == "MIRIAD":
            q = mir.copy()
            q["run"] = q["repeat"].astype(str)
            paired = pd.read_csv(MIRIAD / "multimodal_visits.csv")
            retained = pd.read_csv(MIRIAD / "vision_visits.csv")
        else:
            q = audit[audit.cohort.eq(cohort) & audit.split.eq(split)].copy()
            q["run"] = (
                q.series if cohort == "ADNI" else q.processed_path.str.extract(r"run-(\d+)")[0]
            )
            retained = paired = manifest[manifest.cohort.eq(cohort) & manifest.split.eq(split)]
        keep = q[q.decision == "selected"]
        assert keep.session.is_unique and set(keep.processed_path) == set(retained.processed_path)
        assert not set(keep.subject_id).intersection(manifest[manifest.fold.ge(0)].subject_id)
        eligible = q.session.isin(keep.session)
        missing = q.decision.eq("session_alternative") & ~eligible
        if missing.any():
            assert set(q.loc[missing, "session"]) <= set(
                q.loc[q.decision.eq("outside_primary_window"), "session"]
            )
            print(
                cohort,
                "outside primary window",
                missing.sum(),
                "alternatives",
                q.loc[missing, "session"].nunique(),
                "sessions",
            )
        q = q[eligible]
        cols = [
            "session",
            "subject_id",
            "Group",
            "processed_path",
            "voxel_hash",
            "run",
            "template_r",
            "edge",
            "center_offset",
        ]
        p = keep[cols].merge(
            q[q.decision == "session_alternative"][cols],
            on=["session", "subject_id"],
            suffixes=("_ref", "_alt"),
            validate="1:m",
        )
        assert len(p) == q.decision.eq("session_alternative").sum()
        assert (p.voxel_hash_ref != p.voxel_hash_alt).all() and (p.Group_ref == p.Group_alt).all()
        assert p[["run_ref", "run_alt"]].notna().all().all()
        p["cohort"] = cohort
        p["paired_clinical"] = p.session.isin(paired.session)
        if cohort == "ADNI":
            p["type"] = (p.run_ref == p.run_alt).map(
                {True: "same_series_variant", False: "different_series"}
            )
        else:
            assert (p.run_ref != p.run_alt).all()
            p["type"] = "distinct_run" if cohort == "OASIS3" else "repeat"
        p["pair_weight"] = 1 / p.groupby(["session", "type"]).session.transform("size")
        pairs.append(p)
    allpairs = pd.concat(pairs, ignore_index=True)
    for col in ["processed_path_ref", "processed_path_alt"]:
        assert all(Path(f).is_file() for f in allpairs[col].unique())
    allpairs.to_csv(OUT / "private_pairs.csv", index=False)
    summary = allpairs.groupby(["cohort", "type", "paired_clinical"]).agg(
        pairs=("session", "size"),
        sessions=("session", "nunique"),
        participants=("subject_id", "nunique"),
    )
    summary.to_csv(OUT / "inventory.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
