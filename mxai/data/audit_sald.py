"""Validate SALD anatomy and join demographics without assigning diagnostic labels."""

from mxai.data.sync_sald import ROOT, sync
import json, os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import nibabel as nib
import numpy as np


def check(row):
    sync(row)
    f = ROOT / row[0]
    if f.suffix == ".json":
        json.loads(f.read_text())
        return
    img = nib.load(f)
    arr = np.asanyarray(img.dataobj)
    assert arr.ndim == 3 and np.isfinite(arr).all() and arr.min() < arr.max()
    assert np.isfinite(img.affine).all()
    return dict(
        participant_id=f.name.split("_")[0],
        image=row[0],
        shape="x".join(map(str, img.shape)),
        orientation="".join(nib.aff2axcodes(img.affine)),
    )


if __name__ == "__main__":
    os.umask(0o077)
    inv = pd.read_csv(ROOT / "inventory.csv")
    assert len(inv) == 989 and all((ROOT / n).is_file() for n in inv.path)
    with ThreadPoolExecutor(4) as pool:
        files = pd.DataFrame(
            [r for r in pool.map(check, inv.itertuples(index=False, name=None)) if r]
        )
    d = pd.read_excel(ROOT / "sub_information.xlsx", sheet_name="demographic information")
    d["Sex"] = d.Sex.str.strip()
    assert set(d.Sex) == {"M", "F"}
    d["participant_id"] = d.Sub_ID.map(lambda v: f"sub-{int(v):06d}")
    assert set(d.participant_id) == set(files.participant_id) and len(d) == 494
    joined = d.merge(files, on="participant_id", validate="one_to_one")
    assert all((ROOT / n.replace(".nii.gz", ".json")).is_file() for n in joined.image)
    print(
        joined.groupby(["shape", "orientation"]).size(),
        joined.Sex.value_counts(),
        joined.Age.describe(),
    )
    print({age: int(joined.Age.ge(age).sum()) for age in [55, 60, 65, 70]})
    joined[["participant_id", "Age", "Sex", "image", "shape", "orientation"]].to_csv(
        ROOT / "anatomy_manifest.tsv", sep="\t", index=False
    )
