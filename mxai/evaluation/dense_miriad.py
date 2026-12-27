"""Frozen DenseNet evaluation on all MIRIAD MRI visits."""

import os
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from mxai.fusion.fusion_evaluate import Images, ROOT, OUT, MIRIAD, load_vision
from mxai.models.sfcn_ukb import OUT as MRI


@torch.inference_mode()
def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    dest = OUT / "dense_late"
    dest.mkdir(exist_ok=True)
    d = pd.read_csv(MIRIAD / "vision_visits.csv")
    assert d.session.is_unique and len(d) == 473 and d.subject_id.nunique() == 69
    raw = pd.read_csv(ROOT / "manifest.csv")
    classes = ("CN", "Dementia")
    dev = raw[raw.fold.ge(0) & raw.Group.isin(classes)]
    assert set(dev.cohort) == {"ADNI"} and set(d.subject_id).isdisjoint(dev.subject_id)
    path = MRI / "dense_tuned" / "CN_Dementia" / "development.pt"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((OUT / "OASIS3" / "dense_hashes.json").read_text())[str(path)]
    )
    model = (
        load_vision("dense_tuned", classes, "development", training_sessions=dev.session)
        .cuda()
        .eval()
    )
    chunks = []
    for i, x in enumerate(torch.utils.data.DataLoader(Images(d), batch_size=4, num_workers=3)):
        chunks.append(model(x.cuda()).softmax(1).cpu().numpy())
        if i % 25 == 0:
            print(i * 4, flush=True)
    tab = d[["session", "subject_id", "Group", "visit"]].copy()
    tab[["dense__CN", "dense__Dementia"]] = np.concatenate(chunks)
    tab.to_csv(dest / "miriad_mri.csv", index=False)


if __name__ == "__main__":
    main()
