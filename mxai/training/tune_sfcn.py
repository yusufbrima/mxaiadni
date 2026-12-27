"""Select frozen or partially fine-tuned SFCN on grouped inner folds."""

from mxai.training.tune_medicalnet import run, read_index, TASKS, SCOPES, METRICS
from mxai.models.sfcn_ukb import OUT, UKBSFCN
import numpy as np
import pandas as pd
import torch
import json

if __name__ == "__main__":
    torch.set_num_threads(1)
    d = read_index(OUT)
    maps = torch.from_numpy(np.load(OUT / "stem.npy")).cuda()
    base = (
        UKBSFCN()
        .feature_extractor[4:]
        .eval()
        .to(device="cuda", memory_format=torch.channels_last_3d)
    )
    rows = []
    for classes in TASKS:
        for scope in SCOPES:
            path = OUT / "sfcn" / "_".join(classes) / "optimized" / f"{scope}.json"
            if (
                path.exists()
                and path.stat().st_mtime_ns
                > (path.parent.parent / f"{scope}.pt").stat().st_mtime_ns
            ):
                rows.append(json.loads(path.read_text()))
            else:
                rows.append(run("sfcn", classes, scope, base, maps, d))
            pd.DataFrame(rows).to_csv(OUT / "sfcn_tuned.csv", index=False)
    table = pd.DataFrame(rows)
    g = table[table.scope.str.startswith("fold_")].groupby("task")[METRICS]
    g.mean().to_csv(OUT / "sfcn_tuned_means.csv")
    print(g.mean())
