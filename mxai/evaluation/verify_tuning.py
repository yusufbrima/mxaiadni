"""Verify nested selection, coverage and metrics. Report paired development estimates."""

import json
import numpy as np
import pandas as pd
from mxai.training.tune_tabular import OUT, ROOT, TASKS, METRICS, MODELS, splits, score
from mxai.evaluation.matched_baselines import FIXED as BASE
from mxai.evaluation.evaluation import cluster_draws


def paired(task, dev, correct, left, right):
    delta = correct[left] - correct[right]
    draws, points = [], []
    for fold, g in dev.groupby("fold"):
        d = delta[g.index]
        points.append(d.mean())
        draws.append(
            [np.average(d, weights=w) for w in cluster_draws(g.subject_id, 2000, 42 + fold)]
        )
    lo, hi = np.percentile(np.mean(draws, axis=0) * 100, [2.5, 97.5])
    return dict(
        task=task,
        left=left,
        right=right,
        accuracy_difference_pp=np.mean(points) * 100,
        lower_pp=lo,
        upper_pp=hi,
    )


def main():
    d = pd.read_csv(ROOT / "manifest.csv")
    d = d[d.fold.ge(0)]
    choices = pd.concat(pd.read_csv(OUT / f"{name}_choices.csv") for name in MODELS)
    assert len(choices) == 48 and not choices.duplicated(["task", "model", "outer"]).any()
    configs, changes = {}, []
    for classes in TASKS:
        task = "_".join(classes)
        subset = d[d.Group.isin(classes)]
        dev = subset.sort_values("session").reset_index(drop=True)
        correct = {}
        configs[task] = {}
        for outer in [0, 1, 2, 3, 4, -1]:
            inner = list(splits(subset, outer))
            expected = subset[subset.fold != outer]
            seen = set()
            for tr, va in inner:
                assert set(tr.subject_id).isdisjoint(va.subject_id)
                assert set(tr.session) | set(va.session) == set(expected.session)
                assert seen.isdisjoint(va.session)
                seen.update(va.session)
            assert seen == set(expected.session)
            for name in MODELS:
                choice = choices[
                    (choices.task == task) & (choices.model == name) & (choices.outer == outer)
                ].iloc[0]
                grid = json.loads((OUT / f"{name}_grid.json").read_text())
                assert len({json.dumps(g, sort_keys=True) for g in grid}) == 24
                hist = pd.read_csv(OUT / f"{task}_{name}_{outer}_search.csv")
                assert (
                    len(hist) == 24 * len(inner)
                    and not hist.duplicated(["candidate", "inner"]).any()
                )
                assert np.isfinite(hist[METRICS]).all().all()
                m = hist.groupby("candidate")[METRICS].mean()
                objective = m[METRICS[:3]].mean(axis=1)
                assert np.isclose(objective.max(), choice.inner_score)
                assert np.isclose(objective.loc[choice.candidate], choice.inner_score)
                assert grid[int(choice.candidate)] == json.loads(choice.parameters)
                if outer == -1:
                    configs[task][name] = json.loads(choice.parameters)
                else:
                    pred = pd.read_csv(OUT / f"{task}_{name}_{outer}.csv")
                    p = pred[["p_" + c for c in classes]].to_numpy()
                    assert np.array_equal(np.array(classes)[p.argmax(1)], pred.prediction)
                    observed = score(pd.Index(classes).get_indexer(pred.Group), p)
                    for metric in METRICS:
                        assert np.isclose(choice[metric], observed[metric])
        for name in MODELS:
            for folder, suffix in [(OUT, ""), (BASE, "_fixed")]:
                raw = pd.concat(pd.read_csv(folder / f"{task}_{name}_{i}.csv") for i in range(5))
                raw = raw.sort_values("session").reset_index(drop=True)
                keys = ["session", "subject_id", "fold", "Group"]
                assert raw.session.is_unique
                pd.testing.assert_frame_equal(dev[keys], raw[keys])
                correct[name + suffix] = (raw.prediction == dev.Group).to_numpy(dtype=float)
            changes.append(paired(task, dev, correct, name, name + "_fixed"))
        changes.append(paired(task, dev, correct, MODELS[1], MODELS[0]))
    outer = choices[choices.outer.ge(0)]
    means = outer.groupby(["task", "model"])[METRICS].mean()
    means.to_csv(OUT / "nested_means.csv")
    outer.groupby(["task", "model"])[METRICS].std().to_csv(OUT / "nested_sd.csv")
    (OUT / "selected.json").write_text(json.dumps(configs, indent=2))
    pd.DataFrame(changes).to_csv(OUT / "paired_accuracy.csv", index=False)
    print(means.round(4))
    print(pd.DataFrame(changes).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
