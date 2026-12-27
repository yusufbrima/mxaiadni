"""Build a participant allowlist for new ADNI acquisitions only."""

import re
import pandas as pd
from mxai.config import DATA_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "revision" / "expansion"


def known():
    ids = set()
    for path in DATA_DIR.rglob("*.nii*"):
        match = re.search(r"(\d+_S_\d+)", str(path))
        if match:
            ids.add(match[1])
    for split in ("train", "val", "test"):
        ids.update(pd.read_csv(RESULTS_DIR / f"{split}_split.csv").PTID)
    for pat in ("adni_file_mapping*.csv", "processed_files_mapping*.csv", "ADNI_Combined*.csv"):
        for f in RESULTS_DIR.glob(pat):
            ids.update(pd.read_csv(f, usecols=["subject_id"]).subject_id.dropna())
    return ids


def main():
    ids = known()
    d = pd.read_csv(
        DATA_DIR / "ADNIMERGE_05Dec2025.csv",
        usecols=["PTID", "DX", "EXAMDATE", "VISCODE", "COLPROT", "IMAGEUID"],
    )
    a = d[d.DX.isin(["CN", "MCI", "Dementia"]) & ~d.PTID.isin(ids)].dropna(
        subset=["EXAMDATE", "IMAGEUID"]
    )
    first = a.sort_values(["EXAMDATE", "IMAGEUID"]).drop_duplicates("PTID").copy()
    first["IMAGEUID"] = first.IMAGEUID.astype("Int64")
    assert set(first.PTID).isdisjoint(ids)
    OUT.mkdir(mode=0o700, exist_ok=True, parents=True)
    first.to_csv(OUT / "local_screening.csv", index=False)
    first.PTID.to_csv(OUT / "ida_subjects.txt", index=False, header=False)
    pilotfile = OUT / "pilot_screening.csv"
    if pilotfile.exists():
        pilot = pd.read_csv(pilotfile)
        if not set(pilot.PTID) <= set(first.PTID):
            raise ValueError("Pilot includes previously acquired participants. Refresh before use.")
    else:
        pilot = pd.concat(
            [
                first[first.DX == c].sample(n=n, random_state=42)
                for c, n in [("CN", 33), ("MCI", 34), ("Dementia", 33)]
            ]
        ).sample(frac=1, random_state=42)
        pilot.to_csv(pilotfile, index=False)
    assert pilot.PTID.nunique() == len(pilot) == 100
    pilot.PTID.to_csv(OUT / "pilot_subjects.txt", index=False, header=False)
    for i in range(4):
        pilot.PTID.iloc[i * 25 : i * 25 + 25].to_csv(
            OUT / f"pilot_{i + 1}.txt", index=False, header=False
        )
    print(len(ids), len(first), first.DX.value_counts())


if __name__ == "__main__":
    main()
