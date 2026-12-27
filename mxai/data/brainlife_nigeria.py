"""Audit Brainlife publication 61 release 1. No diagnosis inferred from MRI."""

import json
from pathlib import Path
import pandas as pd

root = Path("/mnt/adni/Nigeria")
meta = root / "metadata"


def read(name):
    return json.loads((meta / f"{name}.json").read_text())


def inventory():
    pub = read("blpub")["pubs"][0]
    release = pub["releases"][0]
    sets = read("blsets")
    subjects = pd.DataFrame(read("blparticipants")["subjects"]).rename(
        columns={"ClincalGroup": "Group"}
    )
    assert subjects.subject.is_unique and len(subjects) == release["subjects"]
    mapping = {s["datatype"]["_id"]: s["datatype"]["name"].split("/")[-1] for s in release["sets"]}
    rows = []
    for d in sets["datasets"]:
        assert release["_id"] in d["publications"] and d["status"] == "stored"
        m = d["meta"]
        rows.append(
            dict(
                dataset=d["_id"],
                subject=m["subject"],
                modality=mapping[d["datatype"]],
                acquisition=m.get("MRAcquisitionType"),
                thickness=m.get("SliceThickness"),
                sequence=m.get("SeriesDescription"),
                bytes=d["size"],
            )
        )
    df = pd.DataFrame(rows)
    assert (
        len(df) == sets["count"]
        and df.dataset.is_unique
        and set(df.subject) == set(subjects.subject)
    )
    counts = pd.crosstab(df.subject, df.modality)
    subjects = subjects.join(counts, on="subject")
    subjects.to_csv(meta / "participants.csv", index=False)
    df.to_csv(meta / "inventory.csv", index=False)
    selection = subjects[subjects.Group.isin(["Control", "Dementia"]) & subjects.t1w.gt(0)]
    selection.to_csv(meta / "t1_candidates.csv", index=False)
    print(pd.crosstab(subjects.Group, subjects.t1w.gt(0)))
    print(
        pd.crosstab(
            df[df.modality.eq("t1w")].acquisition,
            df.subject.map(subjects.set_index("subject").Group),
        )
    )
    print(df.groupby("modality").bytes.agg(["size", "sum"]))


if __name__ == "__main__":
    inventory()
