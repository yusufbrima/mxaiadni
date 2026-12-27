"""Nested transfer learning using label-independent cached features."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.nn import functional as F
from mxai.models.medicalnet_vision import OUT, ROOT, Projection, describe, DIMS, RELEASES
from mxai.training.train_clinical import TASKS, METRICS, partition, inner, score

RECIPES = [
    dict(
        mode=mode,
        dropout=drop,
        lr=lr,
        weight_decay=wd,
        participant=participant,
        smoothing=0.05 if participant else 0.0,
    )
    for mode in DIMS
    for drop, lr, wd, participant in [(0.25, 0.001, 0.01, False), (0.5, 0.0003, 0.05, True)]
]
STEPS = (15, 45, 100)
SCOPES = [*[f"fold_{i}" for i in range(5)], "holdout", "development"]


def read_index(root=OUT):
    d = pd.read_csv(root / "index.csv")
    m = pd.read_csv(ROOT / "manifest.csv")
    pd.testing.assert_frame_equal(d, m.loc[m.fold.ge(0), d.columns].reset_index(drop=True))
    assert set(d.split) == {"train", "val"} and d.groupby("subject_id").fold.nunique().max() == 1
    return d


def pool_features(n):
    maps = [np.load(OUT / f"r{n}_layer{i}.npy", mmap_mode="r") for i in (3, 4)]
    with torch.no_grad():
        pieces = {mode: [] for mode in DIMS}
        for start in range(0, len(maps[0]), 64):
            h, z = [torch.from_numpy(a[start : start + 64].astype("float32")) for a in maps]
            for mode in DIMS:
                pieces[mode].append(describe(h, z, mode))
        for mode, blocks in pieces.items():
            np.save(OUT / f"r{n}_{mode}.npy", torch.cat(blocks).numpy())


def labels(d, classes):
    y = torch.tensor(pd.Index(classes).get_indexer(d.Group), dtype=torch.long)
    assert set(y.tolist()) == set(range(len(classes)))
    return y


def fit(features, tr, va, classes, params, steps, search, input_dim=None):
    torch.manual_seed(42)
    assert set(tr.subject_id).isdisjoint(va.subject_id)
    x = features[tr.index.to_numpy()]
    v = features[va.index.to_numpy()]
    y = labels(tr, classes)
    if len(va):
        t = labels(va, classes)
    w = torch.tensor(
        1 / tr.groupby("subject_id").session.transform("size").to_numpy(), dtype=torch.float32
    )
    w /= w.mean()
    projection = Projection(params["mode"], params["dropout"], input_dim)
    projection.fit_stats(x)
    head = nn.Linear(128, len(classes))
    model = nn.Sequential(projection, head)
    opt = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    records = []
    for step in range(1, steps + 1):
        ids = torch.randint(len(tr), (64,))
        loss = F.cross_entropy(
            model(x[ids]), y[ids], reduction="none", label_smoothing=params["smoothing"]
        )
        if params["participant"]:
            loss = loss * w[ids]
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        opt.step()
        if search and step in STEPS:
            with torch.no_grad():
                p = model.eval()(v).softmax(1).numpy()
            records.append(dict(steps=step, **score(t, p)))
            model.train()
    return model.eval(), records


def run(job):
    torch.set_num_threads(1)
    n, classes, scope = job
    task = "_".join(classes)
    folder = OUT / f"r{n}" / task
    folder.mkdir(parents=True, exist_ok=True)
    d = read_index()
    tr, va = partition(d[d.Group.isin(classes)], scope)
    inputs = {
        mode: torch.from_numpy(np.load(OUT / f"r{n}_{mode}.npy", mmap_mode="c")) for mode in DIMS
    }
    return search_heads(inputs, tr, va, classes, scope, folder, n, RELEASES[n][1])


def search_heads(inputs, tr, va, classes, scope, folder, n, sha):
    task = "_".join(classes)
    hist = []
    for i, (a, b) in enumerate(inner(tr, scope)):
        for j, params in enumerate(RECIPES):
            _, scores = fit(
                inputs[params["mode"]],
                a,
                b,
                classes,
                params,
                max(STEPS),
                True,
                inputs[params["mode"]].shape[1],
            )
            hist.extend(dict(inner=i, recipe=j, **v) for v in scores)
    hist = pd.DataFrame(hist)
    hist.to_csv(folder / f"{scope}_search.csv", index=False)
    avg = hist.groupby(["recipe", "steps"])[METRICS].mean()
    avg["objective"] = avg[METRICS[:3]].mean(axis=1)
    j, steps = map(int, avg.sort_values(["objective", "auroc"], ascending=False).index[0])
    params = RECIPES[j]
    features = inputs[params["mode"]]
    model, _ = fit(features, tr, va, classes, params, steps, False, features.shape[1])
    digest = hashlib.sha256("\n".join(sorted(tr.session)).encode()).hexdigest()
    torch.save(
        dict(
            projection=model[0].state_dict(),
            head=model[1].state_dict(),
            params=params,
            steps=steps,
            training_digest=digest,
            depth=n,
            sha=sha,
            classes=list(classes),
            scope=scope,
        ),
        folder / f"{scope}.pt",
    )
    result = dict(
        task=task, depth=n, scope=scope, recipe=j, steps=steps, inner_score=avg.objective.max()
    )
    if len(va):
        with torch.no_grad():
            p = model(features[va.index.to_numpy()]).softmax(1).numpy()
        pred = va[["subject_id", "session", "Group", "fold"]].copy()
        pred["prediction"] = np.array(classes)[p.argmax(1)]
        for k, c in enumerate(classes):
            pred["p_" + c] = p[:, k]
        pred.to_csv(folder / f"{scope}_predictions.csv", index=False)
        result.update(score(labels(va, classes), p))
    print(n, task, scope, j, steps, round(result["inner_score"], 4), flush=True)
    return result


def main():
    torch.set_num_threads(1)
    read_index()
    (OUT / "recipes.json").write_text(json.dumps(RECIPES, indent=2))
    for n in RELEASES:
        pool_features(n)
    jobs = [(n, c, s) for c in TASKS for n in RELEASES for s in SCOPES]
    with ProcessPoolExecutor(8) as pool:
        results = pd.DataFrame(pool.map(run, jobs))
    results.to_csv(OUT / "selections.csv", index=False)
    g = results[results.scope.str.startswith("fold_")].groupby(["task", "depth"])[METRICS]
    g.mean().to_csv(OUT / "nested_means.csv")
    g.std().to_csv(OUT / "nested_sd.csv")
    print(g.mean())


if __name__ == "__main__":
    main()
