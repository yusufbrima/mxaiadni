"""Build auditable scan-to-visit clinical stage labels. No original files are updated."""

from pathlib import Path
import pandas as pd
import numpy as np
from mxai.config import RESULTS_DIR as ROOT, DATA_DIR

META = DATA_DIR.parent / "oasis3_metadata"
OUT = ROOT / "revision" / "diagnoses"
MCI = ["MCIAMEM", "MCIAPLUS", "MCINON1", "MCINON2"]
AD_FLAGS = ["PROBAD", "POSSAD", "alzdis"]
WINDOW = 365


def stage(d):
    """Use explicit syndrome flags. Etiology does not establish dementia."""
    cn = d.NORMCOG.eq(1)
    dem = d.DEMENTED.eq(1)
    mci = d[MCI].eq(1).any(axis=1)
    other = d.IMPNOMCI.eq(1)
    conflict = cn.astype(int) + dem + mci + other > 1
    invalid = (
        d[["NORMCOG", "DEMENTED", "IMPNOMCI"] + MCI].fillna(0).isin([0, 1]).eq(False).any(axis=1)
    )
    return np.select(
        [
            invalid,
            conflict,
            cn,
            d.NORMCOG.eq(0) & dem,
            d.NORMCOG.eq(0) & d.DEMENTED.eq(0) & mci,
            other,
        ],
        ["invalid_flag", "conflict", "CN", "Dementia", "MCI", "impaired_non_mci"],
        default="unclassified",
    )


def match(scans, visits):
    """Choose closest dated encounter before assessing eligibility. Earlier wins ties."""
    assert scans.processed_path.is_unique and scans.subject_id.notna().all()
    assert not visits.duplicated(["subject_id", "visit_day"]).any()
    pairs = scans.merge(visits, on="subject_id", how="left")
    pairs["gap_days"] = (pairs.scan_day - pairs.visit_day).abs()
    pairs = pairs.sort_values(["gap_days", "visit_day"], na_position="last")
    x = pairs.drop_duplicates("processed_path").copy()
    x["status"] = np.select(
        [
            x.scan_day.isna(),
            x.visit_day.isna(),
            x.gap_days.gt(WINDOW),
            ~x.stage.isin(["CN", "MCI", "Dementia"]),
        ],
        ["missing_scan_date", "no_visit", "outside_window", x.stage.fillna("no_visit")],
        default="included",
    )
    x["Group"] = x.stage.where(x.status.eq("included"))
    assert len(x) == len(scans)
    return x


def adni():
    scans = pd.concat(
        [
            pd.read_csv(
                ROOT / f"{part}_split.csv", usecols=["PTID", "processed_path", "Group", "VISCODE"]
            ).assign(split=part)
            for part in ["train", "val", "test"]
        ],
        ignore_index=True,
    )
    scans = scans.rename(
        columns={"PTID": "subject_id", "Group": "old_group", "VISCODE": "old_visit"}
    )
    assert scans.groupby("subject_id").split.nunique().max() == 1
    assert scans.processed_path.str.extract(r"ADNI_(\d+_S_\d+)")[0].eq(scans.subject_id).all()
    scans["series"] = scans.processed_path.str.extract(r"_(S\d+)_I\d+")
    # Multiple processed variants can share one source MRI series.
    raw = pd.concat([pd.read_csv(p) for p in ROOT.glob("adni_file_mapping*.csv")])
    raw["series"] = raw.file_path.str.extract(r"_(S\d+)_I\d+")
    raw["scan_date"] = raw.file_path.str.extract(r"/(\d{4}-\d{2}-\d{2})_")
    keys = ["subject_id", "series"]
    dates = raw[keys + ["scan_date"]].dropna().drop_duplicates()
    scans = scans.merge(dates, on=keys, how="left", validate="m:1")
    scans["scan_day"] = (pd.to_datetime(scans.scan_date) - pd.Timestamp("1970-01-01")).dt.days
    d = pd.read_csv(
        DATA_DIR / "ADNIMERGE_05Dec2025.csv", usecols=["PTID", "EXAMDATE", "VISCODE", "DX", "DX_bl"]
    )
    d = d.dropna(subset=["DX", "EXAMDATE"]).rename(columns={"PTID": "subject_id"})
    d["visit_day"] = (pd.to_datetime(d.EXAMDATE) - pd.Timestamp("1970-01-01")).dt.days
    d["stage"] = d.DX
    return match(scans, d)


def oasis():
    processed = pd.read_csv(ROOT / "processed_oasis3_file_mapping.csv")
    processed["filename"] = processed.processed_path.map(lambda p: Path(p).name)
    raw = pd.read_csv(ROOT / "oasis3_file_mapping.csv")
    scans = processed.merge(raw, on=["subject_id", "filename"], validate="1:1")
    assert len(scans) == len(processed)
    assert scans.MR_Session.str.extract(r"_d(\d+)")[0].astype(int).eq(scans.MRI_Day).all()
    scans["scan_day"] = scans.MRI_Day
    old = pd.read_csv(
        ROOT / "OASIS3_Combined_Multimodal.csv",
        usecols=["processed_path", "Group", "Visit_Day", "subject_id"],
    )
    scans = scans.merge(
        old.rename(columns={"Group": "old_group", "Visit_Day": "old_visit"}),
        on=["processed_path", "subject_id"],
        how="left",
        validate="1:1",
    )
    assert scans.old_group.count() == len(old)
    cols = (
        [
            "OASISID",
            "OASIS_session_label",
            "days_to_visit",
            "NORMCOG",
            "DEMENTED",
            "IMPNOMCI",
            "alzdisif",
            "PROBADIF",
            "POSSADIF",
        ]
        + MCI
        + AD_FLAGS
    )
    d = pd.read_csv(META / "OASIS3_UDSd1_diagnoses.csv", usecols=cols).rename(
        columns={"OASISID": "subject_id", "days_to_visit": "visit_day"}
    )
    d["stage"] = stage(d)
    d["ad_flag_present"] = d[AD_FLAGS].eq(1).any(axis=1)
    # Skip empty syndrome forms just as ADNI skips missing DX. Keep ambiguous
    # assessments in the timeline so a more distant label cannot replace one.
    observed = d[["NORMCOG", "DEMENTED", "IMPNOMCI"] + MCI].notna().any(axis=1)
    return match(scans, d[observed])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, x in [("ADNI", adni()), ("OASIS3", oasis())]:
        good = x[x.status.eq("included")].copy()
        assert (
            good.gap_days.le(WINDOW).all()
            and good.processed_path.map(lambda p: Path(p).is_file()).all()
        )
        x.to_csv(OUT / f"{name}_audit.csv", index=False)
        good.to_csv(OUT / f"{name}_labels.csv", index=False)
        table = pd.crosstab(x.old_group.fillna("absent"), x.Group.fillna("excluded"))
        table.to_csv(OUT / f"{name}_transitions.csv")
        print(name, len(good), good.subject_id.nunique(), x.status.value_counts(), table, sep="\n")
        if name == "ADNI":
            print(pd.crosstab(good.split, good.Group), good.series.nunique())
        else:
            print(pd.crosstab(good.Group, good.ad_flag_present), good.MR_Session.nunique())


if __name__ == "__main__":
    main()
