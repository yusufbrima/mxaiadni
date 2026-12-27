"""Nested grouped HPO on ADNI development sessions. No held-out scoring."""

import argparse
import hashlib
import json
from itertools import product
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from mxai.evaluation.benchmark_tabular import (
    FEATURES,
    ROOT,
    TASKS,
    WEIGHTS,
    SHA,
    TabPFNClassifier,
    XGBClassifier,
    score,
)

OUT = ROOT.parent / "tabular_hpo"
MODELS = ["XGBoost", "TabPFN3.5"]
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "auroc"]


def space(name):
    if name == "XGBoost":
        grid = dict(
            n_estimators=[60, 120, 200, 320],
            max_depth=[2, 3, 4, 5, 6],
            learning_rate=[0.02, 0.05, 0.1, 0.15],
            min_child_weight=[1, 3, 8, 16],
            subsample=[0.65, 0.8, 1.0],
            colsample_bytree=[0.6, 0.8, 1.0],
            reg_alpha=[0.0, 0.1, 1.0],
            reg_lambda=[0.5, 1.0, 3.0, 10.0],
            gamma=[0.0, 0.1, 1.0],
        )
        return [
            dict(n_estimators=150, max_depth=4, learning_rate=0.05),
            *ParameterSampler(grid, n_iter=23, random_state=42),
        ]
    # Auto retains the checkpoint defaults. The other three configurations
    # average probabilities after temperature scaling each member.
    return [
        dict(
            n_estimators=n,
            balance_probabilities=b,
            **({} if t is None else dict(average_before_softmax=False, softmax_temperature=t)),
        )
        for n, b, t in product([8, 4, 16], [False, True], [None, 0.5, 1.5, 2.5])
    ]


def candidates(name, grid, x, y, z):
    fitted = {}
    for params in grid:
        if name == "XGBoost":
            model = XGBClassifier(**params, n_jobs=1, random_state=42, tree_method="hist")
            p = model.fit(x, y).predict_proba(z)
        else:
            n = params["n_estimators"]
            if n not in fitted:
                model = TabPFNClassifier(
                    model_path=WEIGHTS, device="cuda", random_state=42, n_estimators=n
                )
                model.fit(x, y)
                fitted[n] = model, model.predict_raw_logits(z)
            model, logits = fitted[n]
            p = (
                model.logits_to_probabilities(
                    logits, **{k: v for k, v in params.items() if k != "n_estimators"}
                )
                .detach()
                .cpu()
                .numpy()
            )
        assert np.array_equal(model.classes_, np.arange(len(np.unique(y))))
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
        yield p


def arrays(tr, va, classes):
    assert not set(tr.subject_id).intersection(va.subject_id)
    assert set(tr.Group) == set(va.Group) == set(classes)
    proc = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    x = proc.fit_transform(tr[FEATURES]).astype("float32")
    z = proc.transform(va[FEATURES]).astype("float32")
    idx = pd.Index(classes)
    return x, idx.get_indexer(tr.Group), z, idx.get_indexer(va.Group)


def splits(d, outer):
    if outer == -1:
        for f in range(5):
            yield d[d.fold != f], d[d.fold == f]
    else:
        sub = d[d.fold != outer]
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=42 + outer)
        for a, b in cv.split(sub, sub.Group, sub.subject_id):
            yield sub.iloc[a], sub.iloc[b]


def search(d, classes, name, outer, grid, *, output=OUT):
    task = "_".join(classes)
    prefix = output / f"{task}_{name}_{outer}"
    records = []
    for i, (tr, va) in enumerate(splits(d, outer)):
        x, y, z, t = arrays(tr, va, classes)
        for j, p in enumerate(candidates(name, grid, x, y, z)):
            records.append(dict(candidate=j, inner=i, **score(t, p)))
    history = pd.DataFrame(records)
    history.to_csv(str(prefix) + "_search.csv", index=False)
    means = history.groupby("candidate")[METRICS].mean()
    means["objective"] = means[METRICS[:3]].mean(axis=1)
    best = int(means.sort_values(["objective", "auroc"], ascending=False, kind="stable").index[0])
    result = dict(
        task=task,
        model=name,
        outer=outer,
        candidate=best,
        parameters=json.dumps(grid[best], sort_keys=True),
        inner_score=means.at[best, "objective"],
    )
    if outer != -1:
        va = d[d.fold == outer]
        x, y, z, t = arrays(d[d.fold != outer], va, classes)
        p = next(candidates(name, [grid[best]], x, y, z))
        pred = va[["subject_id", "session", "fold", "Group"]].copy()
        pred["prediction"] = np.array(classes)[p.argmax(1)]
        for i, c in enumerate(classes):
            pred["p_" + c] = p[:, i]
        pred.to_csv(str(prefix) + ".csv", index=False)
        result.update(score(t, p))
    print(task, name, outer, best, round(result["inner_score"], 4), flush=True)
    return result


def main(name, *, tasks=TASKS, output=OUT):
    output.mkdir(exist_ok=True)
    grid = space(name)
    assert len(grid) == 24
    if name == "TabPFN3.5":
        with WEIGHTS.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    (output / f"{name}_grid.json").write_text(json.dumps(grid, indent=2))
    d = pd.read_csv(ROOT / "manifest.csv")
    d = d[d.fold.ge(0)].copy()
    assert set(d.split) == {"train", "val"} and d.subject_id.nunique() == 567
    assert d.groupby("subject_id").fold.nunique().max() == 1
    results = []
    for classes in tasks:
        subset = d[d.Group.isin(classes)]
        for outer in [0, 1, 2, 3, 4, -1]:
            result = search(subset, classes, name, outer, grid, output=output)
            results.append(result)
            pd.DataFrame(results).to_csv(output / f"{name}_choices.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    main(parser.parse_args().model)
