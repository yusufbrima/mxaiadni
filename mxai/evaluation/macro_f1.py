"""Visit-level macro F1 with participant bootstrap weights."""

import numpy as np
from sklearn.metrics import f1_score


def macro_interval(y, pred, weights):
    """Return macro F1 and percentile bounds, omitting draws missing a class."""
    y, pred, weights = map(np.asarray, (y, pred, weights))
    if y.ndim != 1 or not y.size or pred.shape != y.shape:
        raise ValueError("Expected matching nonempty label vectors")
    if weights.ndim != 2 or weights.shape[1] != y.size:
        raise ValueError("Expected one bootstrap weight per observation per draw")
    classes = np.unique(y)
    if not np.isin(pred, classes).all():
        raise ValueError("Prediction outside the observed classes")
    # Two times true positives divided by actual plus predicted class counts.
    actual = (y[:, None] == classes).astype(float)
    called = (pred[:, None] == classes).astype(float)
    totals = weights @ np.column_stack((2 * actual * called, actual + called, actual))
    numerator, denom, support = np.split(totals, 3, axis=1)
    valid = (support > 0).all(axis=1)
    if not valid.any():
        raise ValueError("No bootstrap draw contains all classes")
    draws = (numerator[valid] / denom[valid]).mean(axis=1)
    point = f1_score(y, pred, labels=classes, average="macro")
    for i in np.flatnonzero(valid)[:2]:
        check = f1_score(y, pred, labels=classes, average="macro", sample_weight=weights[i])
        assert np.isclose((numerator[i] / denom[i]).mean(), check)
    return point, *np.percentile(draws, [2.5, 97.5])
