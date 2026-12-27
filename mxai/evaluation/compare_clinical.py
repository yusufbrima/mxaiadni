"""Paired participant-bootstrap comparison of fixed outer-fold predictions."""

import pandas as pd
import numpy as np
from mxai.models.clinical_encoder import OUT, TASKS
from mxai.evaluation.evaluation import cluster_draws


def main():
    rows = []
    for classes in TASKS:
        task = "_".join(classes)
        for baseline in ["XGBoost", "TabPFN3.5"]:
            points, draws = [], []
            for i in range(5):
                paths = [
                    OUT / task / f"fold_{i}_predictions.csv",
                    OUT.parent / "tabular_hpo" / f"{task}_{baseline}_{i}.csv",
                ]
                a, b = [pd.read_csv(path).set_index("session").sort_index() for path in paths]
                keys = ["Group", "subject_id", "fold"]
                pd.testing.assert_frame_equal(a[keys], b[keys])
                assert a.index.is_unique and a.fold.eq(i).all()
                delta = (a.prediction == a.Group).astype(float) - (b.prediction == b.Group).astype(
                    float
                )
                points.append(delta.mean())
                draws.append(
                    [
                        np.average(delta.to_numpy(), weights=w)
                        for w in cluster_draws(a.subject_id, 2000, 42 + i)
                    ]
                )
            lo, hi = np.percentile(np.mean(draws, axis=0) * 100, [2.5, 97.5])
            rows.append(
                dict(
                    task=task,
                    baseline=baseline,
                    neural_minus_baseline_pp=np.mean(points) * 100,
                    lower_pp=lo,
                    upper_pp=hi,
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "paired_accuracy.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
