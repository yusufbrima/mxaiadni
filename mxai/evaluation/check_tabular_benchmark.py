"""Validate OOF coverage and bootstrap paired fold-mean accuracy differences."""

import numpy as np
import pandas as pd
from mxai.evaluation.benchmark_tabular import ROOT, OUT, TASKS
from mxai.evaluation.evaluation import cluster_draws


def check(classes):
    task = "_".join(classes)
    keys = ["session", "subject_id", "Group", "fold"]

    def ordered(df):
        assert df.session.is_unique
        return df.sort_values("session").reset_index(drop=True)

    manifest = pd.read_csv(ROOT / "manifest.csv", usecols=keys)
    dev = ordered(manifest[manifest.Group.isin(classes) & manifest.fold.ge(0)])
    assert dev.groupby("subject_id").fold.nunique().max() == 1
    correct = []
    for model in ["XGBoost", "TabPFN3.5"]:
        pred = ordered(pd.concat(pd.read_csv(OUT / f"{task}_{model}_{i}.csv") for i in range(5)))
        pd.testing.assert_frame_equal(dev[keys], pred[keys])
        correct.append(pred.prediction.eq(dev.Group).to_numpy(dtype=float))
    diff = correct[1] - correct[0]
    samples = []
    for fold, g in dev.groupby("fold"):
        # Resample whole participants within each validation fold, preserving pairing.
        delta = diff[g.index]
        samples.append(
            [np.average(delta, weights=w) for w in cluster_draws(g.subject_id, 2000, 42 + fold)]
        )
    lo, hi = np.percentile(np.mean(samples, axis=0) * 100, [2.5, 97.5])
    point = pd.Series(diff).groupby(dev.fold).mean().mean() * 100
    return dict(
        task=task,
        participants=dev.subject_id.nunique(),
        sessions=len(dev),
        tabpfn_minus_xgb_accuracy_pp=point,
        lower_pp=lo,
        upper_pp=hi,
    )


if __name__ == "__main__":
    result = pd.DataFrame(map(check, TASKS))
    print(result.to_string(index=False))
    result.to_csv(OUT / "paired_accuracy.csv", index=False)
