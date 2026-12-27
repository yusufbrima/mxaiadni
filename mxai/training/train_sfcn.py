"""Nested SFCN projection and head selection with the MedicalNet search protocol."""

from mxai.training.train_medicalnet import (
    read_index,
    search_heads,
    partition,
    TASKS,
    SCOPES,
    RECIPES,
    METRICS,
    ProcessPoolExecutor,
)
from mxai.models.sfcn_ukb import OUT, SHA, DIMS
import numpy as np
import pandas as pd
import torch
import json


def run(job):
    classes, scope = job
    d = read_index(OUT)
    tr, va = partition(d[d.Group.isin(classes)], scope)
    folder = OUT / "sfcn" / "_".join(classes)
    folder.mkdir(exist_ok=True, parents=True)
    inputs = {
        mode: torch.from_numpy(np.load(OUT / f"sfcn_{mode}.npy", mmap_mode="c")) for mode in DIMS
    }
    return search_heads(inputs, tr, va, classes, scope, folder, "sfcn", SHA)


if __name__ == "__main__":
    torch.set_num_threads(1)
    (OUT / "recipes.json").write_text(json.dumps(RECIPES, indent=2))
    with ProcessPoolExecutor(8) as pool:
        results = pd.DataFrame(pool.map(run, [(c, s) for c in TASKS for s in SCOPES]))
    results.to_csv(OUT / "sfcn_scores.csv", index=False)
    print(results[results.scope.str.startswith("fold_")].groupby("task")[METRICS].mean())
