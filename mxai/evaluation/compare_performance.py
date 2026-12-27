"""Paired changes from the fixed epoch-20 cross-attention model, in percentage points."""

import numpy as np
import pandas as pd
from mxai.config import RESULTS_DIR
from mxai.evaluation.evaluation import cluster_draws

DIRECTORY = RESULTS_DIR / "revision" / "performance"


def measures(frame, w):
    cm = np.bincount(3 * frame.y_true.values + frame.y_pred.values, weights=w, minlength=9).reshape(
        3, 3
    )
    tp = cm.diagonal()
    n = cm.sum(1)
    if not n.min():
        return np.array([tp.sum() / n.sum(), np.nan, np.nan])
    return np.array([tp.sum() / n.sum(), np.mean(tp / n), np.mean(2 * tp / (n + cm.sum(0)))])


def compare(cohort):
    base, blend = [
        pd.read_csv(DIRECTORY / f"{name}_predictions_{cohort}.csv")
        for name in ["cross_attn", "blend"]
    ]
    fields = ["subject_id", "y_true"]
    pd.testing.assert_frame_equal(base[fields], blend[fields])

    def delta(w):
        return 100 * (measures(blend, w) - measures(base, w))

    draws = np.array([delta(w) for w in cluster_draws(base.subject_id, 1000, 42)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        dict(
            cohort=cohort,
            metric=["Accuracy", "Balanced Accuracy", "Macro F1"],
            delta_pp=delta(np.ones(len(base))),
            lower_pp=lo,
            upper_pp=hi,
        )
    )


if __name__ == "__main__":
    report = pd.concat([compare(c) for c in ["adni", "oasis3"]])
    report.to_csv(DIRECTORY / "paired_changes.csv", index=False)
    print(report.to_string(index=False))
