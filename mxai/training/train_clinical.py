"""Grouped nested optimization of neural tabular encoders. Run in mxai."""

import os

# Set native thread limits before importing numerical libraries in each worker.
# ruff: noqa: E402

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn import functional as F

from mxai.models.clinical_encoder import FEATURES, OUT, ROOT, TASKS, ClinicalClassifier

# 8 training recipes x 3 optimization horizons. All tasks use the same search.
RECIPES = [
    dict(zip(("width", "bins", "dropout", "depth", "lr", "decay", "smooth", "participant"), row))
    for row in [
        (32, 0, 0.15, 1, 0.003, 0.01, 0.0, False),
        (64, 0, 0.3, 2, 0.002, 0.01, 0.05, True),
        (128, 0, 0.35, 1, 0.003, 0.05, 0.05, False),
        (64, 4, 0.15, 1, 0.003, 0.01, 0.0, True),
        (64, 8, 0.25, 1, 0.002, 0.05, 0.03, False),
        (64, 8, 0.3, 2, 0.002, 0.01, 0.05, True),
        (64, 16, 0.25, 1, 0.002, 0.05, 0.0, False),
        (128, 16, 0.35, 2, 0.001, 0.01, 0.03, True),
    ]
]
STEPS = [45, 120, 260]
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "auroc"]


def data(df, classes):
    x = torch.tensor(df[FEATURES].to_numpy(dtype=np.float32))
    y = torch.tensor(pd.Index(classes).get_indexer(df.Group), dtype=torch.long)
    assert set(y.tolist()) == set(range(len(classes)))
    w = torch.tensor(
        1 / df.groupby("subject_id").session.transform("size").to_numpy(), dtype=torch.float32
    )
    return x, y, w / w.mean()


def score(y, p):
    y = y.numpy()
    pred = p.argmax(1)
    return dict(
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro"),
        auroc=roc_auc_score(y, p[:, 1])
        if p.shape[1] == 2
        else roc_auc_score(y, p, multi_class="ovr", average="macro"),
    )


def fit(batch, n, recipe, steps, validation=None):
    x, y, w = batch
    torch.manual_seed(42)
    params = RECIPES[recipe]
    model = ClinicalClassifier(params, n, n_features=x.shape[1])
    model.encoder.fit_transform_stats(x)
    features = model.encoder.transform(x)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["decay"])
    rows = []
    for step in range(1, steps + 1):
        idx = torch.randint(len(y), (128,))
        logits = model.head(model.encoder.net(features[idx]))
        loss = F.cross_entropy(logits, y[idx], label_smoothing=params["smooth"], reduction="none")
        if params["participant"]:
            loss = loss * w[idx]
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        opt.step()
        if validation is not None and step in STEPS:
            model.eval()
            with torch.no_grad():
                p = model(validation[0]).softmax(1).numpy()
            rows.append(dict(recipe=recipe, steps=step, **score(validation[1], p)))
            model.train()
    return model.eval(), rows


def partition(d, scope):
    if scope == "development":
        return d, d.iloc[:0]
    if scope == "holdout":
        return d[d.split == "train"], d[d.split == "val"]
    f = int(scope[-1])
    return d[d.fold != f], d[d.fold == f]


def inner(tr, scope):
    if scope == "development":
        for f in range(5):
            yield tr[tr.fold != f], tr[tr.fold == f]
    else:
        seed = 42 + int(scope[-1]) if scope.startswith("fold_") else 42
        for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(
            tr, tr.Group, tr.subject_id
        ):
            yield tr.iloc[a], tr.iloc[b]


def run(job, *, output=OUT):
    classes, scope = job
    torch.set_num_threads(1)
    task = "_".join(classes)
    out = output / task
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "manifest.csv")
    d = d[d.fold.ge(0) & d.Group.isin(classes)]
    assert set(d.split) == {"train", "val"}
    tr, va = partition(d, scope)
    assert set(tr.subject_id).isdisjoint(va.subject_id)
    rows = []
    for i, (a, b) in enumerate(inner(tr, scope)):
        assert set(a.subject_id).isdisjoint(b.subject_id)
        train, val = data(a, classes), data(b, classes)
        for j in range(len(RECIPES)):
            _, scores = fit(train, len(classes), j, max(STEPS), val)
            rows.extend(dict(inner=i, **row) for row in scores)
    hist = pd.DataFrame(rows)
    hist.to_csv(out / f"{scope}_search.csv", index=False)
    means = hist.groupby(["recipe", "steps"])[METRICS].mean()
    means["objective"] = means[METRICS[:3]].mean(axis=1)
    j, steps = map(int, means.sort_values(["objective", "auroc"], ascending=False).index[0])
    model, _ = fit(data(tr, classes), len(classes), j, steps)
    digest = hashlib.sha256("\n".join(sorted(tr.session)).encode()).hexdigest()
    record = dict(
        state=model.state_dict(),
        params=RECIPES[j],
        steps=steps,
        features=FEATURES,
        classes=list(classes),
        scope=scope,
        training_digest=digest,
    )
    torch.save(record, out / f"{scope}.pt")
    result = dict(
        task=task,
        scope=scope,
        recipe=j,
        steps=steps,
        inner_score=means.objective.max(),
        train_sessions=len(tr),
        val_sessions=len(va),
    )
    if len(va):
        x, y, _ = data(va, classes)
        with torch.no_grad():
            p = model(x).softmax(1).numpy()
        pred = va[["subject_id", "session", "Group", "fold"]].copy()
        pred["prediction"] = np.array(classes)[p.argmax(1)]
        for k, c in enumerate(classes):
            pred["p_" + c] = p[:, k]
        pred.to_csv(out / f"{scope}_predictions.csv", index=False)
        result.update(score(y, p))
    print(result, flush=True)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recipes.json").write_text(json.dumps(RECIPES, indent=2))
    jobs = [
        (task, scope)
        for task in TASKS
        for scope in [*[f"fold_{i}" for i in range(5)], "holdout", "development"]
    ]
    with ProcessPoolExecutor(7) as pool:
        scores = pd.DataFrame(pool.map(run, jobs))
    scores.to_csv(OUT / "selections.csv", index=False)
    nested = scores[scores.scope.str.startswith("fold_")].groupby("task")[METRICS]
    nested.mean().to_csv(OUT / "nested_means.csv")
    nested.std().to_csv(OUT / "nested_sd.csv")
    print(nested.mean())


if __name__ == "__main__":
    main()
