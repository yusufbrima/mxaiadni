"""Apply the foundation study's primary timing and predictor rules to NACC."""

import os
from pathlib import Path

import pandas as pd

from mxai.data.align_clinical import PRIMARY, day, nearest

ROOT = Path("/mnt/adni/NACC/202609")
OLD = ROOT / "evaluation"
NEW = ROOT / "aligned180"


def main():
    os.umask(0o077)
    assert ROOT.parents[1].is_mount() and PRIMARY == 180
    NEW.mkdir(exist_ok=True)
    x = pd.read_csv(OLD / "audit.csv")
    x["scan_day"] = day(x.study_date)
    x["visit_day"] = day(x.VISITDATE)
    x["gap_days"] = (x.visit_day - x.scan_day).abs()
    assert (x.visit_day - x.scan_day == x.days_visit_minus_scan).all()
    x["AGE"] = x.NACCAGE + (x.scan_day - x.visit_day) / 365.25
    x["AGE"] = x.AGE.where(x.AGE.between(18, 115))
    x["PTEDUCAT"] = x.EDUC.where(x.EDUC.between(0, 35))
    d = pd.read_csv(
        ROOT / "raw/investigator_nacc75.csv",
        encoding="latin1",
        usecols=["NACCID", "VISITDATE", "TRAILB"],
    ).rename(columns={"NACCID": "subject_id", "TRAILB": "TRABSCOR"})
    d["day"] = day(d.VISITDATE)
    nearest(x, d, "TRABSCOR", [])
    x["decision"] = x.decision.replace(
        {"selected": "pass", "same_day_alternative": "pass", "duplicate": "pass"}
    )
    passed = x[x.decision == "pass"].sort_values(
        ["template_r", "edge", "processed_path"], ascending=[False, True, True]
    )
    passed = passed.assign(late=passed.gap_days.gt(PRIMARY)).sort_values("late", kind="stable")
    unique = passed.drop_duplicates("voxel_hash")
    chosen = unique.drop_duplicates("session")
    x.loc[passed.index, "decision"] = "duplicate"
    x.loc[unique.index, "decision"] = "same_day_alternative"
    x.loc[chosen.index, "decision"] = "outside_primary_window"
    x.loc[chosen[~chosen.late].index, "decision"] = "selected"
    x.to_csv(NEW / "audit.csv", index=False)
    m = x[x.decision == "selected"].sort_values(["subject_id", "study_date"])
    p = m.dropna(subset=["AGE", "Female", "APOE4", "PTEDUCAT", "TRABSCOR"])
    assert m.session.is_unique and m.gap_days.max() <= 180 and p.TRABSCOR_offset.abs().max() <= 180
    for name, frame in [("mri", m), ("multimodal", p)]:
        frame.to_csv(NEW / f"{name}_cohort.csv", index=False)
        print(name, len(frame), frame.subject_id.nunique(), frame.Group.value_counts().to_dict())
    print(x.decision.value_counts())
    for f in ["adni_stack.joblib", "registration_failures.csv", "lock.json"]:
        (NEW / f).symlink_to(OLD / f) if not (NEW / f).exists() else None
    for b in ("sfcn", "dense"):
        folder = NEW / "explanations" / b
        folder.mkdir(parents=True, exist_ok=True)
        for co in ["ADNI", "OASIS3"]:
            if not (folder / co).exists():
                (folder / co).symlink_to(OLD / "explanations" / b / co, target_is_directory=True)
    (NEW / "transfer").mkdir(exist_ok=True)
    for f in (OLD / "transfer").glob("ADNI_*"):
        if not (NEW / "transfer" / f.name).exists():
            (NEW / "transfer" / f.name).symlink_to(f)


if __name__ == "__main__":
    main()
