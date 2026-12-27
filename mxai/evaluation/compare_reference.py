"""Score native DenseNet and fixed task projections alongside nested transfer models."""

from mxai.training.train_medicalnet import (
    read_index,
    partition,
    fit,
    score,
    labels,
    TASKS,
    METRICS,
    SCOPES,
    RECIPES,
    OUT as MEDICAL,
)
from mxai.models.sfcn_ukb import OUT
import hashlib
import numpy as np
import pandas as pd
import torch


def dense_scores(scope):
    folder = OUT / "dense121"
    d = read_index(OUT)
    x = torch.from_numpy(np.load(folder / f"{scope}.npy"))
    native = np.load(folder / f"{scope}_native.npy")
    tr, va = partition(d, scope)
    path = folder / f"{scope}.pt"
    assert torch.load(path, weights_only=True, map_location="cpu")["sessions"] == sorted(tr.session)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(va):
        yield dict(
            depth="dense121_native",
            scope=scope,
            task="_".join(TASKS[0]),
            **score(labels(va, TASKS[0]), native[va.index]),
        )
    for classes in TASKS:
        task = "_".join(classes)
        target = folder / task
        target.mkdir(exist_ok=True)
        a, b = partition(d[d.Group.isin(classes)], scope)
        assert set(tr.subject_id).isdisjoint(b.subject_id)
        params = RECIPES[0]
        model, _ = fit(x, a, b, classes, params, 45, False, 1024)
        digest = hashlib.sha256("\n".join(sorted(a.session)).encode()).hexdigest()
        torch.save(
            dict(
                projection=model[0].state_dict(),
                head=model[1].state_dict(),
                params=params,
                steps=45,
                training_digest=digest,
                depth="dense121",
                sha=sha,
                classes=list(classes),
                scope=scope,
            ),
            target / f"{scope}.pt",
        )
        if len(b):
            p = model(x[b.index.values]).softmax(1).detach().numpy()
            pred = b[["subject_id", "session", "Group", "fold"]].copy()
            pred["prediction"] = np.array(classes)[p.argmax(1)]
            for k, c in enumerate(classes):
                pred["p_" + c] = p[:, k]
            pred.to_csv(target / f"{scope}_predictions.csv", index=False)
            yield dict(depth="dense121", scope=scope, task=task, **score(labels(b, classes), p))


if __name__ == "__main__":
    dense = pd.DataFrame(row for s in SCOPES for row in dense_scores(s))
    dense.to_csv(OUT / "dense_scores.csv", index=False)
    results = pd.concat([dense, pd.read_csv(OUT / "sfcn_scores.csv")])
    folds = results[results.scope.str.startswith("fold_")].groupby(["task", "depth"])[METRICS]
    assert (folds.count() == 5).all().all()
    folds.std().to_csv(OUT / "reference_sd.csv")
    other = pd.read_csv(MEDICAL / "optimized_means.csv")
    other = other[other.depth != "selected"].copy()
    other["depth"] = "resnet" + other.depth.astype(str)
    table = pd.concat([folds.mean().reset_index(), other]).sort_values(["task", "depth"])
    table.to_csv(OUT / "comparison.csv", index=False)
    print(table.to_string(index=False))
    from mxai.evaluation.compare_medicalnet import main as paired_comparison

    paired_comparison(OUT)
