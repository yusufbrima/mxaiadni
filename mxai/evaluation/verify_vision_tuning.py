"""Validate tuned checkpoints, split membership and score reproduction as runs finish."""

import numpy as np
import pandas as pd
import torch
from mxai.training.train_medicalnet import (
    read_index,
    partition,
    score,
    labels,
    METRICS,
    TASKS,
    SCOPES,
)
from mxai.models.sfcn_ukb import OUT
from mxai.models.medicalnet_vision import load_vision


def audit(name):
    dense = name == "dense_tuned"
    d = read_index(OUT)
    rows = []
    for classes in TASKS:
        task = "_".join(classes)
        eligible = d[d.Group.isin(classes)]
        folder = OUT / name / task if dense else OUT / "sfcn" / task / "optimized"
        seen = []
        for scope in SCOPES:
            tr, va = partition(eligible, scope)
            assert set(tr.subject_id).isdisjoint(va.subject_id)
            model = load_vision(name, classes, scope, training_sessions=tr.session)
            assert model.encoder.embed_dim == 128
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            search = pd.read_csv(folder / f"{scope}_search.csv")
            if dense:
                assert search.state.isin(["COMPLETE", "PRUNED"]).sum() == 9
                assert (search.state == "COMPLETE").any()
            else:
                assert set(search.finetune) == {0, 24, 72}
                assert len(search) == (15 if scope == "development" else 9)
                avg = search.groupby("finetune")[METRICS].mean()
                avg["objective"] = avg[METRICS[:3]].mean(axis=1)
                best = avg.sort_values(["objective", "auroc"], ascending=False).index[0]
                item = torch.load(folder / f"{scope}.pt", map_location="cpu", weights_only=True)
                assert best == item["finetune_steps"]
            if not len(va):
                continue
            pred = pd.read_csv(folder / f"{scope}_predictions.csv")
            cols = ["subject_id", "session", "Group", "fold"]
            pd.testing.assert_frame_equal(pred[cols], va[cols].reset_index(drop=True))
            p = pred[["p_" + c for c in classes]].values
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)
            assert (p >= 0).all() and np.array_equal(
                np.array(classes)[p.argmax(1)], pred.prediction
            )
            if scope.startswith("fold_"):
                seen.extend(pred.session)
                rows.append(dict(task=task, scope=scope, **score(labels(va, classes), p)))
        assert sorted(seen) == sorted(eligible.session)
    summary = pd.DataFrame(rows).groupby("task")[METRICS].mean()
    source = OUT / name / "means.csv" if dense else OUT / "sfcn_tuned_means.csv"
    np.testing.assert_allclose(
        summary, pd.read_csv(source, index_col="task").loc[summary.index, METRICS]
    )
    print(name, summary, flush=True)
    return summary.assign(model=name)


if __name__ == "__main__":
    import sys

    names = sys.argv[1:] or ["sfcn_tuned", "dense_tuned"]
    tables = [audit(name) for name in names]
    if len(tables) == 2:
        pd.concat(tables).to_csv(OUT / "verified_tuning.csv")
