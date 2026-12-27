"""Freeze one MRI per session, partitions, train-only transforms and shift summaries."""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedGroupKFold
from mxai.data.align_clinical import OUT, FEATURES, TESTS, PRIMARY

CLASSES = ["CN", "MCI", "Dementia"]
PANELS = {
    "all": FEATURES,
    "demographic_genetic": FEATURES[:4],
    "without_mmse": [f for f in FEATURES if f != "MMSE"],
    "without_digit": [f for f in FEATURES if f != "DIGITSCOR"],
}
IMAGE = [
    "coverage",
    "edge",
    "gradient",
    "template_r",
    "center_offset",
    "mean",
    "sd",
    "p99",
    "background",
]
KEYS = ["cohort", "subject_id", "session", "processed_path", "split", "fold", "Group", "target"]


def assign(x):
    assert x.session.is_unique and x.voxel_hash.is_unique
    assert x.subject_id.notna().all() and x.groupby("subject_id").split.nunique().max() == 1
    assert x.split.eq("external").equals(x.cohort.eq("OASIS3"))
    x["target"] = x.Group.map(dict(zip(CLASSES, range(len(CLASSES)))))
    x["fold"] = -1
    dev = x[x.split.isin(["train", "val"])]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (_, v) in enumerate(cv.split(dev, dev.target, dev.subject_id)):
        x.loc[dev.index[v], "fold"] = i
    assert x.groupby("subject_id").fold.nunique().max() == 1
    assert x.loc[dev.index, "fold"].ge(0).all()
    assert x.target.notna().all()
    return x


def write_set(path, parts):
    path.mkdir(exist_ok=True, parents=True)
    train = parts["train"]
    assert set(train.Group) == set(CLASSES)
    processor = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    processor.fit(train[FEATURES])
    joblib.dump(processor, path / "clinical.joblib")
    weights = 1 / train.groupby("subject_id").session.transform("size")
    freq = weights.groupby(train.Group).sum()
    balanced = weights / train.Group.map(freq)
    pd.DataFrame(
        dict(
            session=train.session,
            participant_weight=weights / weights.mean(),
            balanced_weight=balanced / balanced.mean(),
        )
    ).to_csv(path / "train_weights.csv", index=False)
    for key, frame in parts.items():
        if key != "train":
            assert not set(train.subject_id).intersection(frame.subject_id)
        out = frame[KEYS].copy()
        vals = processor.transform(frame[FEATURES]).astype("float32")
        assert np.isfinite(vals).all()
        out[FEATURES] = vals
        out.to_csv(path / f"{key}.csv", index=False)


def summarize(x):
    columns = FEATURES + IMAGE + ["gap_days"]
    summary = []
    shift = []
    for label in ["All"] + CLASSES:
        d = x if label == "All" else x[x.Group.eq(label)]
        for c in columns:
            for cohort, f in d.groupby("cohort"):
                v = f[c]
                summary.append(
                    dict(
                        cohort=cohort,
                        stage=label,
                        feature=c,
                        n=len(v),
                        missing=v.isna().sum(),
                        missing_fraction=v.isna().mean(),
                        mean=v.mean(),
                        std=v.std(),
                        minimum=v.min(),
                        median=v.median(),
                        q1=v.quantile(0.25),
                        q3=v.quantile(0.75),
                        maximum=v.max(),
                    )
                )
            a, b = [d.loc[d.cohort.eq(k), c] for k in ["ADNI", "OASIS3"]]
            sd = np.sqrt((a.var() + b.var()) / 2)
            shift.append(
                dict(
                    stage=label,
                    feature=c,
                    adni=a.mean(),
                    oasis3=b.mean(),
                    smd=(b.mean() - a.mean()) / sd if sd else np.nan,
                    missing_difference=b.isna().mean() - a.isna().mean(),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "distributions.csv", index=False)
    pd.DataFrame(shift).to_csv(OUT / "shift.csv", index=False)
    flags = []
    for c in columns:
        training = x.loc[x.split.eq("train"), c]
        p, q = training.quantile([0.25, 0.75])
        if q == p or c in ["Female", "APOE4"]:
            continue
        lo, hi = p - 3 * (q - p), q + 3 * (q - p)
        v = x.loc[x[c].lt(lo) | x[c].gt(hi), ["session", "cohort", c]].rename(columns={c: "value"})
        flags.append(v.assign(feature=c, lower=lo, upper=hi))
    pd.concat(flags).to_csv(OUT / "outlier_flags.csv", index=False)
    for col in ["SITE", "Manufacturer", "ManufacturersModelName", "MagneticFieldStrength"]:
        x.groupby(["cohort", col, "Group"], dropna=False).size().rename("n").to_csv(
            OUT / f"{col}.csv"
        )
    for col in ["split", "fold", "cohort"]:
        x.groupby([col, "Group"]).agg(
            sessions=("session", "size"), participants=("subject_id", "nunique")
        ).to_csv(OUT / f"by_{col}.csv")
    x.groupby(["cohort", "subject_id"]).agg(
        sessions=("session", "size"),
        stages=("Group", "nunique"),
        first_day=("scan_day", "min"),
        last_day=("scan_day", "max"),
    ).to_csv(OUT / "participants.csv")
    x.groupby("split")[FEATURES].agg(["count", "mean", "std"]).to_csv(OUT / "split_features.csv")


def main():
    df = pd.read_csv(OUT / "audit.csv")
    x = assign(
        df[df.decision.eq("selected")].sort_values(["cohort", "subject_id", "scan_day"]).copy()
    )
    x[KEYS + FEATURES].to_csv(OUT / "manifest.csv", index=False)
    x[
        KEYS
        + ["scan_day", "visit_day", "gap_days"]
        + [t + "_offset" for t in TESTS]
        + ["series", "voxel_hash", "file_hash", "qc_id"]
    ].to_csv(OUT / "provenance.csv", index=False)
    (OUT / "schema.json").write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "features": PANELS,
                "window_days": PRIMARY,
                "seed": 42,
                "units": "one processed MRI per participant and scan day",
            },
            indent=2,
        )
    )
    write_set(OUT / "holdout", dict(tuple(x.groupby("split"))))
    dev = x[x.fold.ge(0)]
    for i in range(5):
        write_set(OUT / f"fold_{i}", {"train": dev[dev.fold.ne(i)], "val": dev[dev.fold.eq(i)]})
    summarize(x)
    print(
        pd.crosstab(x.split, x.Group),
        x.groupby("split").subject_id.nunique(),
        pd.crosstab(dev.fold, dev.Group),
        sep="\n",
    )


if __name__ == "__main__":
    main()
