"""Build external-only MIRIAD tables from the three original XNAT CSV exports."""

from pathlib import Path
import hashlib
import json
import os
import pandas as pd

ROOT = Path(os.environ.get("MIRIAD_ROOT", "/mnt/adni/MIRIAD")).expanduser()
KEY = "EXT_CLINICALASSESSMENTDATA ID"
FEATURES = ["AGE", "Female", "MMSE"]


def build(root=ROOT):
    paths = [
        root / f"MIRIAD_{name}.csv"
        for name in ("ClinicalAssessment", "MR_Sessions", "MR_Sessions_with_Clinical")
    ]
    clinical, mr, joined = [pd.read_csv(p) for p in paths]
    assert len(mr) == 708 and mr["MR ID"].is_unique
    assert len(clinical) == 268 and clinical[KEY].is_unique
    assert clinical.Subject.nunique() == 69 and set(mr.Subject) == set(clinical.Subject)
    assert set(mr.Group) == {"AD", "Control"} and set(mr["M/F"]) == {"M", "F"}
    assert clinical.MMSE.between(0, 30).all() and mr.Age.between(0, 120).all()
    subjects = mr[["Subject", "Group", "M/F"]].drop_duplicates()
    assert subjects.Subject.is_unique
    mr["Visit_ID"] = mr["MR ID"].str.replace(r"_MR_\d+$", "", regex=True)
    clinical["Visit_ID"] = clinical[KEY].str.replace(r"_MMSE$", "", regex=True)
    for frame in (mr, clinical):
        assert frame.Visit_ID.str.replace(r"_\d+$", "", regex=True).eq(frame.Subject).all()
    # Independently reconstruct the XNAT joined table, including missing assessments.
    linked = mr.merge(
        clinical.drop(columns="Gender"),
        on=["Subject", "Visit_ID"],
        how="left",
        validate="many_to_one",
    )

    def ordered(frame):
        return frame.sort_values("MR ID").reset_index(drop=True)

    pd.testing.assert_frame_equal(ordered(linked[joined.columns]), ordered(joined))
    ages = mr[["Subject", "Visit_ID", "Age"]].drop_duplicates()
    assert ages.Visit_ID.is_unique and len(ages) == 523
    d = clinical.merge(subjects, on="Subject", validate="many_to_one").merge(
        ages, on=["Subject", "Visit_ID"], how="left", validate="one_to_one"
    )
    assert d.Gender.map({"female": "F", "male": "M"}).eq(d["M/F"]).all()
    d["visit"] = d.Visit_ID.str.rsplit("_", n=1).str[-1].astype(int)
    d["Female"] = d.Gender.eq("female").astype(int)
    d["source_group"] = d.Group
    d["Group"] = d.source_group.map({"Control": "CN", "AD": "Dementia"})
    d["target"] = d.Group.eq("Dementia").astype(int)
    d["cohort"], d["split"] = "MIRIAD", "external"
    d = d.rename(columns={"Subject": "subject_id", "Visit_ID": "session", "Age": "AGE"})
    cols = [
        "cohort",
        "subject_id",
        "session",
        "visit",
        "split",
        "source_group",
        "Group",
        "target",
    ] + FEATURES
    d = d[cols].sort_values(["subject_id", "visit"]).reset_index(drop=True)
    base = d[d.visit.eq(1)]
    paired = d.dropna(subset=FEATURES)
    complete = base.dropna(subset=FEATURES)
    assert base.subject_id.nunique() == len(base) == 69 and base.target.sum() == 46
    assert len(complete) == 68 and len(paired) == 263 and paired.subject_id.nunique() == 69
    assert d.session.is_unique and set(base.subject_id) == set(d.subject_id)
    crosswalk = linked.loc[linked[KEY].notna(), ["Subject", "Visit_ID", "MR ID"]].copy()
    crosswalk.columns = ["subject_id", "session", "mr_id"]
    assert len(crosswalk) == 332 and set(crosswalk.session) == set(paired.session)
    out = root / "tabular"
    out.mkdir(mode=0o700, exist_ok=True)
    tables = {
        "baseline": base,
        "baseline_complete": complete,
        "longitudinal": d,
        "longitudinal_complete": paired,
        "mr_crosswalk": crosswalk,
    }
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    schema = dict(
        features=FEATURES,
        classes=["CN", "Dementia"],
        primary="baseline.csv",
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        rows={k: len(v) for k, v in tables.items()},
    )
    (out / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    (out / "README.md").write_text("""# MIRIAD external tabular cohort

Use baseline.csv for participant-level evaluation. Visit 1 is the baseline clinical assessment. The source group is participant-level and remains fixed across visits. Control maps to CN (0), AD to Dementia (1). This cohort has no MCI or non-AD dementia group.

The only predictors are AGE in years from a matching MR visit, Female (1 for female, 0 for male), and MMSE. One baseline age and four follow-up ages are missing. No later ages were substituted. Use preprocessing fitted on ADNI alone or report the complete-case sensitivity analysis. The seven-feature model requires a separately trained reduced comparator for a matched feature evaluation.

Longitudinal files contain one row per clinical assessment. Complete files require all three predictors. Use participant-level clustering for longitudinal intervals. mr_crosswalk.csv links 332 MR records to 263 clinical visits. Repeated scans are not separate clinical assessments. No MRI files are required to build these tables.

At baseline the observed MMSE ranges are 12–26 in AD and 27–30 in controls. Report a prespecified MMSE-only comparator and avoid deriving thresholds from MIRIAD. CDR rating and sum of boxes are recorded only for AD in these exports and are excluded. Never use IDs, diagnosis columns, visit number or target as predictors.
""")
    print(
        base.groupby("Group").agg(
            n=("target", "size"),
            ages=("AGE", "count"),
            female=("Female", "sum"),
            min_mmse=("MMSE", "min"),
            max_mmse=("MMSE", "max"),
        )
    )
    print(schema["rows"])


if __name__ == "__main__":
    os.umask(0o077)
    build()
