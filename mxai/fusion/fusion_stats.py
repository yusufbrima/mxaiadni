"""Paired subject-cluster bootstrap of visit-level macro OVR AUROC, with ties."""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from mxai.config import RESULTS_DIR

OUT = RESULTS_DIR / "revision" / "fusion_study"


def auc_draws(y, p, weights):
    result = []
    for k in range(p.shape[1]):
        # Aggregate tied scores before computing concordant case-control pairs.
        vals, ix = np.unique(p[:, k], return_inverse=True)
        order = ix.argsort()
        start = np.r_[0, 1 + np.flatnonzero(np.diff(ix[order]))]
        case = y[order] == k
        w = weights[:, order]
        pos = np.add.reduceat(w * case, start, axis=1)
        neg = np.add.reduceat(w * ~case, start, axis=1)
        den = pos.sum(1) * neg.sum(1)
        num = (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1)
        result.append(np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0))
    return np.mean(result, axis=0)


def stats(path, paired=False):
    d = pd.read_csv(path)
    classes = path.stem.split("_")
    y = pd.Index(classes).get_indexer(d.Group)
    assert y.min() >= 0 and d.session.is_unique
    names = list(dict.fromkeys(col.split("__")[0] for col in d if "__" in col))
    ids, g = np.unique(d.subject_id, return_inverse=True)
    n = len(ids)
    counts = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=2000)
    w = np.vstack([np.ones(len(d)), counts[:, g]])
    preds = {key: d[[key + "__" + c for c in classes]].values for key in names}
    draws = {key: auc_draws(y, p, w) for key, p in preds.items()}
    for key, p in preds.items():
        a = draws[key]
        pred = p.argmax(1)
        assert np.isclose(
            a[0],
            roc_auc_score(
                y, p[:, 1] if len(classes) == 2 else p, multi_class="ovr", average="macro"
            ),
        )
        lo, hi = np.nanpercentile(a[1:], [2.5, 97.5])
        conf = p.max(1)
        bins = np.minimum((10 * conf).astype(int), 9)
        ece = abs(np.bincount(bins, weights=conf - (pred == y))).sum() / len(y)
        row = dict(
            cohort=str(path.parent.relative_to(OUT)),
            task=path.stem,
            model=key,
            subjects=n,
            scans=len(y),
            accuracy=accuracy_score(y, pred),
            balanced_accuracy=balanced_accuracy_score(y, pred),
            macro_f1=f1_score(y, pred, average="macro"),
            auroc=a[0],
            low=lo,
            high=hi,
            valid_draws=np.isfinite(a[1:]).sum(),
            brier=np.mean(((p - np.eye(len(classes))[y]) ** 2).sum(1)),
            ece=ece,
            nll=log_loss(y, p / p.sum(1, keepdims=True)),
        )
        refs = ["clinical", "vision", "baseline", "joint_both", "XGBoost", "TabPFN3.5"]
        if paired and key.startswith("dense_"):
            refs.extend(["dense", key.removeprefix("dense_")])
        for ref in refs:
            if ref in draws:
                delta = a - draws[ref]
                l, h = np.nanpercentile(delta[1:], [2.5, 97.5])
                row.update({ref + "_delta": delta[0], ref + "_lo": l, ref + "_hi": h})
        yield row


if __name__ == "__main__":
    os.umask(0o077)
    rows = []
    for cohort in ("ADNI", "OASIS3", "MIRIAD"):
        assert (OUT / cohort / "complete").is_file()
        for path in sorted((OUT / cohort).rglob("*.csv")):
            rows.extend(stats(path))
            print(path, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "statistics.csv", index=False)
