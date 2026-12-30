"""Lock NACC evaluation to the five observed predictors at the diagnostic visit."""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "transfer", "maps"))
    stage = parser.parse_args().stage
    os.umask(0o077)
    out = Path(os.environ["NACC_EVALUATION"])
    assert out.name == "primary5192"
    src = out.parent / "aligned180"
    out.mkdir(exist_ok=True)
    old = pd.read_csv(out.parent / "evaluation/multimodal_cohort.csv")
    old = old[old.days_visit_minus_scan.abs() <= 180]
    d = pd.read_csv(src / "multimodal_cohort.csv")
    d = d[d.session.isin(old.session)].reset_index(drop=True)
    assert len(d) == len(old) == d.session.nunique() == 5192 and d.subject_id.nunique() == 4105
    assert d.Group.value_counts().to_dict() == dict(CN=3578, MCI=1211, Dementia=403)
    cols = ["subject_id", "image", "Group", "PTEDUCAT", "Female", "APOE4", "TRABSCOR", "VISITDATE"]
    pd.testing.assert_frame_equal(
        d[cols],
        old.set_index("session").loc[d.session, cols].reset_index(drop=True),
        check_dtype=False,
    )
    assert d[cols + ["AGE"]].notna().all().all() and d.days_visit_minus_scan.abs().le(180).all()
    if stage == "prepare":
        import nacc_evaluate as ev

        ev.out = out
        for name in ["adni_stack.joblib", "registration_failures.csv"]:
            shutil.copy2(src / name, out / name)
        audit = pd.read_csv(src / "audit.csv")
        audit.loc[audit.decision.eq("selected") & ~audit.session.isin(d.session), "decision"] = (
            "missing_same_visit_predictor"
        )
        print(audit.decision.value_counts())
        assert audit.decision.eq("selected").sum() == 5192
        audit.to_csv(out / "audit.csv", index=False)
        for name in ["mri", "multimodal"]:
            d.to_csv(out / (name + "_cohort.csv"), index=False)
        ev.report(d, out, 1000)
    elif stage == "transfer":
        from mxai.evaluation.nacc_transfer import DEST, summarize

        DEST.mkdir(exist_ok=True)
        t = src / "transfer"
        for f in t.iterdir():
            if f.name.startswith(("ADNI", "OASIS3", "NACC_hashes")):
                shutil.copy2(f, DEST / f.name)
        idx = pd.read_csv(t / "NACC_index.csv")
        keep = idx.session.isin(d.session)
        sub = idx[keep].reset_index(drop=True)
        pd.testing.assert_frame_equal(sub, d[sub.columns])
        sub.to_csv(DEST / "NACC_index.csv", index=False)
        with np.load(t / "NACC_predictions.npz") as p:
            pred = {k: p[k][keep] for k in p.files}
        np.savez_compressed(DEST / "NACC_predictions.npz", **pred)
        summarize(sub, pred, "NACC")
    elif stage == "maps":
        from mxai.explainability.nacc_xai import label

        for b in ("dense", "sfcn"):
            path = out / "explanations" / b
            path.mkdir(parents=True, exist_ok=True)
            for co in ["ADNI", "OASIS3"]:
                if not (path / co).exists():
                    (path / co).symlink_to(src / "explanations" / b / co)
            (path / "NACC").mkdir(exist_ok=True)
            for s in d.session:
                name = label(s) + ".npz"
                f = src / "explanations" / b / "NACC" / name
                if f.exists() and not (path / "NACC" / name).exists():
                    os.link(f, path / "NACC" / name)


if __name__ == "__main__":
    main()
