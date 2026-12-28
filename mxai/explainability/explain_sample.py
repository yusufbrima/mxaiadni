"""Fix a balanced technical sample independently of scores or maps."""

from __future__ import annotations

import hashlib
import os

import pandas as pd

from mxai.explainability.explain_setup import OUT, REV, frame


def key(value: str) -> str:
    """Give each candidate a deterministic ordering independent of model predictions."""
    return hashlib.sha256(("explanation-42|" + value).encode()).hexdigest()


def main() -> None:
    """Select the spatial pilot before examining explanation quality."""
    os.umask(0o077)
    d = frame().reset_index()
    p = pd.read_csv(REV / "explanation_design" / "private_pairs.csv")
    p = p[p.paired_clinical & p.type.ne("different_series")].copy()
    p["order"] = p.processed_path_alt.map(key)
    p = p.sort_values("order").drop_duplicates("session").set_index("session")
    result = []
    for cohort in ("ADNI", "OASIS3", "MIRIAD"):
        used = set()
        for group in ("CN", "Dementia", "MCI"):
            if group == "MCI" and cohort == "MIRIAD":
                continue
            rows = d[d.cohort.eq(cohort) & d.Group.eq(group) & ~d.subject_id.isin(used)].copy()
            if group != "MCI":
                rows = rows[rows.session.isin(p.index)]
            rows["visit_order"] = rows.session.map(key)
            rows["order"] = rows.subject_id.map(key)
            sub = (
                rows.sort_values(["order", "visit_order"])
                .drop_duplicates("subject_id")
                .head(8)
                .copy()
            )
            assert len(sub) == 8
            used.update(sub.subject_id)
            if group != "MCI":
                sub["alternate"] = p.loc[sub.session].processed_path_alt.values
                sub["repeat_type"] = p.loc[sub.session].type.values
                assert (
                    p.loc[sub.session].processed_path_ref.values == sub.processed_path.values
                ).all()
            result.append(
                sub[
                    ["cohort", "subject_id", "session", "Group", "processed_path"]
                    + ([] if group == "MCI" else ["alternate", "repeat_type"])
                ]
            )
    df = pd.concat(result)
    assert df.subject_id.is_unique
    df.to_csv(OUT / "spatial_sample.csv", index=False)
    print(df.groupby(["cohort", "Group"]).size())


if __name__ == "__main__":
    main()
