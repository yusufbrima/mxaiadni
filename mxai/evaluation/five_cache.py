"""Recover frozen vision embeddings only, in the locked NACC session order."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mxai.intermediate.intermediate_features import Scans
from mxai.intermediate.intermediate_train import ROOT, describe, load_vision, trunk_of

N = Path("/mnt/adni/NACC/202609/primary5192")
DEST = N / "five"
TASK = "CN_MCI_Dementia"
CLASSES = tuple(TASK.split("_"))
FIVE = ["AGE", "PTEDUCAT", "APOE4", "Female", "TRABSCOR"]


@torch.no_grad()
def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    d = pd.read_csv(N / "multimodal_cohort.csv")
    idx = pd.read_csv(N / "transfer/NACC_index.csv")
    assert len(d) == 5192 and d[idx.columns].equals(idx) and d.session.is_unique
    train = pd.read_csv(ROOT / "manifest.csv").query("fold>=0")
    models = {
        b: load_vision(b + "_tuned", CLASSES, "development", training_sessions=train.session)
        .cuda()
        .eval()
        for b in ["sfcn", "dense"]
    }
    z = {b: [] for b in models}
    for i, x in enumerate(torch.utils.data.DataLoader(Scans(d), batch_size=1, num_workers=3)):
        x = x.cuda()
        for b, net in models.items():
            v = net.encoder.projection(describe(net, b, trunk_of(net, b, x)))
            z[b].append(v.cpu())
        if i % 150 == 0:
            print("NACC", i, len(d), flush=True)
    res = {"session": d.session.tolist()}
    ref = np.load(N / "transfer/NACC_predictions.npz")
    for b, net in models.items():
        v = torch.cat(z[b])
        p = net.head(v.cuda()).softmax(1).cpu().numpy()
        print(b, "max delta", abs(p - ref[b + "_mri"]).max())
        res[b] = v
        res[b + "_logits"] = net.head(v.cuda()).cpu()
    torch.save(res, DEST / "nacc.pt")


if __name__ == "__main__":
    main()
