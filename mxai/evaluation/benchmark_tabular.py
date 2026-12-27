"""Local paired comparison on the five frozen ADNI development folds only."""

import os

os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from tabpfn import TabPFNClassifier
from mxai.config import RESULTS_DIR

ROOT = RESULTS_DIR / "revision" / "foundation"
OUT = RESULTS_DIR / "revision" / "tabular_benchmark"
WEIGHTS = Path.home() / ".cache/adni-bench/tabpfn-v3.5-20260909.safetensors"
SHA = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
TASKS = [("CN", "MCI", "Dementia"), ("CN", "Dementia"), ("CN", "MCI"), ("MCI", "Dementia")]
FEATURES = json.loads((ROOT / "schema.json").read_text())["features"]["all"]


def load(fold, split, classes):
    d = pd.read_csv(
        ROOT / f"fold_{fold}" / f"{split}.csv",
        usecols=["subject_id", "session", "Group", "fold"] + FEATURES,
    )
    d = d[d.Group.isin(classes)].copy()
    assert d.fold.eq(fold).eq(split == "val").all()
    assert set(d.Group) == set(classes)
    return d, d[FEATURES].to_numpy(dtype=np.float32), pd.Index(classes).get_indexer(d.Group)


def score(y, p):
    pred = p.argmax(1)
    auc = (
        roc_auc_score(y, p[:, 1])
        if p.shape[1] == 2
        else roc_auc_score(y, p, multi_class="ovr", average="macro")
    )
    return dict(
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro"),
        auroc=auc,
    )


def compare(name, classes, fold):
    train, x, y = load(fold, "train", classes)
    val, z, t = load(fold, "val", classes)
    assert set(train.subject_id).isdisjoint(val.subject_id)
    model = (
        XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            tree_method="hist",
            n_jobs=4,
            random_state=42,
        )
        if name == "XGBoost"
        else TabPFNClassifier(model_path=WEIGHTS, device="cuda", random_state=42, n_estimators=8)
    )
    model.fit(x, y)
    p = model.predict_proba(z)
    assert np.array_equal(model.classes_, np.arange(len(classes)))
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
    task = "_".join(classes)
    d = val[["subject_id", "session", "fold", "Group"]].copy()
    d["prediction"] = np.array(classes)[p.argmax(1)]
    for i, c in enumerate(classes):
        d["p_" + c] = p[:, i]
    d.to_csv(OUT / f"{task}_{name}_{fold}.csv", index=False)
    return dict(task=task, model=name, fold=fold, sessions=len(val), **score(t, p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ["XGBoost", "TabPFN3.5"]:
        if name == "TabPFN3.5":
            with WEIGHTS.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                    raise ValueError("Checkpoint digest mismatch")
        for classes in TASKS:
            for fold in range(5):
                row = compare(name, classes, fold)
                print(row, flush=True)
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUT / "fold_scores.csv", index=False)
    scores = pd.DataFrame(rows)
    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "auroc"]
    means = scores.groupby(["task", "model"])[metrics].mean()
    means.to_csv(OUT / "mean_scores.csv")
    scores.groupby(["task", "model"])[metrics].std().to_csv(OUT / "sd_scores.csv")
    print(means.round(4))


if __name__ == "__main__":
    main()
