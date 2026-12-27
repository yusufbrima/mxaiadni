"""Visit-aware multimodal linkage. Source visits and gaps stay outside the feature list."""

import pandas as pd
from mxai.data.reconcile_diagnoses import DATA_DIR, META, OUT as LABELS
from mxai.data.mri_audit import OUT

TESTS = ["MMSE", "DIGITSCOR", "TRABSCOR"]
FEATURES = ["AGE", "PTEDUCAT", "APOE4", "Female"] + TESTS
LIMITS = {"MMSE": (0, 30), "DIGITSCOR": (0, 93), "TRABSCOR": (1, 300)}
WINDOWS = [30, 90, 180, 365]
PRIMARY = 180


def day(col):
    return (pd.to_datetime(col) - pd.Timestamp("1970-01-01")).dt.days


def nearest(scans, visits, name, audit):
    """Ignore invalid and discordant same-day scores. No diagnosis used to select a score."""
    v = visits[["subject_id", "day", name]].dropna().copy()
    valid = v[name].between(*LIMITS[name])
    conflicting = v.groupby(["subject_id", "day"])[name].transform("nunique").gt(1)
    audit.append(
        dict(
            cohort=scans.cohort.iloc[0],
            test=name,
            source_nonmissing=len(v),
            out_of_range=(~valid).sum(),
            discordant_rows=conflicting.sum(),
        )
    )
    v = v[valid & ~conflicting].drop_duplicates()
    pairs = scans[["subject_id", "processed_path", "scan_day"]].merge(v, on="subject_id")
    pairs["offset"] = pairs.day - pairs.scan_day
    pairs["gap"] = pairs.offset.abs()
    best = (
        pairs[pairs.gap.le(max(WINDOWS))]
        .sort_values(["gap", "day"])
        .drop_duplicates("processed_path")
        .set_index("processed_path")
    )
    scans[name + "_offset"] = scans.processed_path.map(best.offset)
    scans[name + "_365"] = scans.processed_path.map(best[name])
    scans[name] = scans[name + "_365"].where(scans[name + "_offset"].abs().le(PRIMARY))


def load(name):
    x = pd.read_csv(LABELS / f"{name}_labels.csv")
    x["cohort"] = name
    return x


def adni(audit):
    x = load("ADNI")
    d = pd.read_csv(
        DATA_DIR / "ADNIMERGE_05Dec2025.csv",
        usecols=["PTID", "VISCODE", "EXAMDATE", "AGE", "PTEDUCAT", "APOE4", "PTGENDER", "SITE"]
        + TESTS,
    )
    d = d.rename(columns={"PTID": "subject_id"})
    d["day"] = day(d.EXAMDATE)
    base = d.loc[
        d.VISCODE.eq("bl"), ["subject_id", "AGE", "day", "PTEDUCAT", "APOE4", "PTGENDER", "SITE"]
    ]
    x = x.merge(base, on="subject_id", how="left", validate="m:1")
    x["AGE"] += (x.scan_day - x.day) / 365.25
    x["Female"] = x.PTGENDER.map({"Male": 0, "Female": 1})
    x["session"] = x.subject_id + "_" + x.scan_date
    for test in TESTS:
        nearest(x, d, test, audit)
    return x


def oasis(audit):
    x = load("OASIS3")

    def read(name, cols):
        return pd.read_csv(META / f"OASIS3_{name}.csv", usecols=["OASISID"] + cols).rename(
            columns={"OASISID": "subject_id", "days_to_visit": "day"}
        )

    demo = read("demographics", ["EDUC", "GENDER", "APOE", "AgeatEntry"])
    x = x.merge(demo, on="subject_id", how="left", validate="m:1")
    x["AGE"] = x.AgeatEntry + x.scan_day / 365.25
    x["Female"] = x.GENDER.map({1: 0, 2: 1})
    x["PTEDUCAT"] = x.EDUC
    x["APOE4"] = x.APOE.map({22: 0, 23: 0, 24: 1, 33: 0, 34: 1, 44: 2})
    x["session"] = x.MR_Session
    x["split"] = "external"
    b = read("UDSb4_cdr", ["days_to_visit", "MMSE"])
    c = read("UDSc1_cognitive_assessments", ["days_to_visit", "tmb", "digsym"]).rename(
        columns={"tmb": "TRABSCOR", "digsym": "DIGITSCOR"}
    )
    for test in TESTS:
        nearest(x, b if test == "MMSE" else c, test, audit)
    meta = pd.read_csv(
        META / "OASIS3_MR_json.csv",
        low_memory=False,
        usecols=[
            "subject_id",
            "filename",
            "scan category",
            "MagneticFieldStrength",
            "Manufacturer",
            "ManufacturersModelName",
        ],
    )
    meta = meta.loc[meta["scan category"].eq("T1w")].copy()
    meta["filename"] = meta.filename.str.replace(".json", ".nii.gz", regex=False)
    return x.merge(meta, on=["subject_id", "filename"], how="left", validate="m:1")


def windows(x):
    rows = []
    for cohort, d in x.groupby("cohort"):
        for w in WINDOWS:
            ok = d.gap_days.le(w)
            matched = d[[t + "_offset" for t in TESTS]].abs().le(w)
            rows.append(
                dict(
                    cohort=cohort,
                    days=w,
                    diagnosis_eligible=ok.sum(),
                    participants=d.loc[ok, "subject_id"].nunique(),
                    complete_cognition=(matched.all(axis=1) & ok).sum(),
                    **{t: (matched[t + "_offset"] & ok).sum() for t in TESTS},
                )
            )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    audit = []
    x = pd.concat([adni(audit), oasis(audit)], ignore_index=True)
    assert x.processed_path.is_unique
    for col, lo, hi in [("AGE", 18, 115), ("Female", 0, 1), ("APOE4", 0, 2), ("PTEDUCAT", 0, 35)]:
        assert x[col].dropna().between(lo, hi).all()
    columns = (
        [
            "cohort",
            "subject_id",
            "session",
            "processed_path",
            "split",
            "Group",
            "scan_day",
            "visit_day",
            "gap_days",
            "series",
            "SITE",
            "Manufacturer",
            "ManufacturersModelName",
            "MagneticFieldStrength",
        ]
        + FEATURES
        + [t + s for t in TESTS for s in ["_offset", "_365"]]
    )
    x[columns].to_csv(OUT / "aligned.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "score_checks.csv", index=False)
    print(windows(x).to_string(index=False))
    print(x.groupby("cohort")[FEATURES].count())


if __name__ == "__main__":
    main()
