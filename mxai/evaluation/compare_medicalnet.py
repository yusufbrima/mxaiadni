"""Paired out-of-fold performance and stage-selection summary for the vision models."""

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from mxai.models.clinical_encoder import TASKS, OUT as CLINICAL
from mxai.evaluation.evaluation import cluster_draws
from mxai.models.medicalnet_vision import OUT


def main(references=None):
    dest = references or OUT
    pairs = [("r10", "r18"), ("selected", "clinical")]
    if references:
        pairs = [("sfcn", m) for m in ("r10", "r18", "dense121", "clinical")]
    selected = pd.read_csv(OUT / "backbone_choices.csv")
    selected = selected[selected.scope.str.startswith("fold_")]
    changes, recalls = [], []
    for classes in TASKS:
        task = "_".join(classes)
        per_fold = []
        per_model = {m: [] for m in ("r18", "r10", "selected", "clinical")}
        if references:
            per_model.update(sfcn=[], dense121=[])
        for i in range(5):
            scope = f"fold_{i}"
            depth = selected.loc[selected.scope.eq(scope) & selected.task.eq(task), "depth"].item()
            name = f"{scope}_predictions.csv"
            files = {m: OUT / m / task / "optimized" / name for m in ("r18", "r10")}
            files["clinical"] = CLINICAL / task / name
            if references:
                files.update({m: references / m / task / name for m in ("sfcn", "dense121")})
            frames = {m: pd.read_csv(f).set_index("session").sort_index() for m, f in files.items()}
            frames["selected"] = frames[f"r{depth}"]
            ref = frames["r18"]
            for m, f in frames.items():
                cols = ["subject_id", "Group", "fold"]
                pd.testing.assert_frame_equal(ref[cols], f[cols])
                per_model[m].append(f)
            per_fold.append(frames)
        for model, frames in per_model.items():
            d = pd.concat(frames)
            assert d.index.is_unique and d.groupby("subject_id").fold.nunique().max() == 1
            for stage, r in zip(
                classes, recall_score(d.Group, d.prediction, labels=list(classes), average=None)
            ):
                recalls.append(dict(task=task, model=model, stage=stage, recall=r))
        for left, right in pairs:
            points, draws = [], []
            for i, frames in enumerate(per_fold):
                a, b = frames[left], frames[right]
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
            changes.append(
                dict(
                    task=task,
                    left=left,
                    right=right,
                    delta_pp=np.mean(points) * 100,
                    lower_pp=lo,
                    upper_pp=hi,
                )
            )
    pd.DataFrame(recalls).to_csv(dest / "recall.csv", index=False)
    summary = pd.DataFrame(changes)
    summary.to_csv(dest / "paired_accuracy.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
