"""Scan-level performance with participant-cluster percentile intervals."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def cluster_draws(ids, repeats, seed):
    """Sample participants with replacement, retaining all visits each time."""
    codes, unique = pd.factorize(np.asarray(ids, dtype=object))
    if (codes < 0).any() or len(unique) < 2:
        raise ValueError("Need complete IDs for at least two participants")
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        counts = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)))
        yield counts[codes]


def evaluate_scans(
    frame, id_col, classes, labels, preds, probs, model, path, n_bootstrap=1000, ci=95, seed=42
):
    """Use an unshuffled loader. Never adjust predictions using test prevalence."""
    classes = list(classes)
    y, pred = np.asarray(labels), np.asarray(preds)
    ids = frame[id_col].to_numpy()
    k = len(classes)
    if not np.array_equal(y, pd.Index(classes).get_indexer(frame["Group"])) or set(y) != set(
        range(k)
    ):
        raise ValueError("Check class coverage, label encoding and record order")
    if pred.shape != y.shape or not np.isin(pred, np.arange(k)).all():
        raise ValueError("Invalid predicted labels")
    raw = pd.DataFrame({"subject_id": ids, "y_true": y, "y_pred": pred})
    if probs is not None:
        probs = np.asarray(probs, dtype=float)
        if (
            probs.shape != (len(y), k)
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid probabilities")
        for i, name in enumerate(classes):
            raw[f"p_{name}"] = probs[:, i]

    def scores(weights):
        cm = np.bincount(k * y + pred, weights=weights, minlength=k * k).reshape(k, k)
        support = cm.sum(1)
        tp = cm.diagonal()
        negatives = cm.sum() - support
        fp = cm.sum(0) - tp
        with np.errstate(invalid="ignore", divide="ignore"):
            recall = tp / support
            specificity = 1 - fp / negatives
            f1 = 2 * tp / (support + cm.sum(0))
        acc = tp.sum() / cm.sum()
        out = {
            "Accuracy": acc,
            "Micro F1": acc,
            "Balanced Accuracy": recall.mean(),
            "Macro F1": f1.mean() if support.min() else np.nan,
            "Majority Accuracy": support.max() / cm.sum(),
        }
        if probs is not None:
            out["AUROC"] = (
                np.mean(
                    [roc_auc_score(y == i, probs[:, i], sample_weight=weights) for i in range(k)]
                )
                if support.min()
                else np.nan
            )
        for i, name in enumerate(classes):
            out[f"Sensitivity {name}"] = recall[i]
            out[f"Specificity {name}"] = specificity[i]
        return out

    point = scores(np.ones(len(y)))
    draws = pd.DataFrame(scores(w) for w in cluster_draws(ids, n_bootstrap, seed))
    alpha = (100 - ci) / 200
    report = pd.DataFrame(
        {
            "Model": model,
            "Metric": list(point),
            "Point_Est": list(point.values()),
            "CI_Lower": draws.quantile(alpha).values,
            "CI_Upper": draws.quantile(1 - alpha).values,
            "CI_Level": f"{ci}%",
            "N_Bootstrap": n_bootstrap,
            "Valid_Draws": draws.count().values,
            "Bootstrap_Unit": "participant",
            "Participants": len(pd.unique(ids)),
            "Scans": len(y),
            "Class_Order": "|".join(classes),
            "Class_Counts": "|".join(map(str, np.bincount(y))),
        }
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(path, index=False)
    prediction_name = path.stem.replace("_results", "_predictions")
    if prediction_name == path.stem:
        prediction_name += "_predictions"
    raw.to_csv(path.with_name(prediction_name + ".csv"), index=False)
    print(report.iloc[:, :5].to_string(index=False))
    return report
