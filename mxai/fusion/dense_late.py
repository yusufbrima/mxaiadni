"""Supplementary DenseNet late fusion using fixed ADNI out-of-fold rules."""

import os
import hashlib
import json
import joblib
import pandas as pd
import numpy as np
from scipy.special import softmax
from mxai.fusion.fusion_late import OUT, BASE, ROOT, TASKS, NAMES, fit, apply
from mxai.fusion.fusion_stats import stats

DEST = OUT / "dense_late"
DENSE = ROOT.parent / "vision_reference" / "dense_tuned"
KEYS = ["subject_id", "session", "Group"]
METHODS = ["equal", "prob", "logit", "stack", "confidence"]


def aligned(d, paths):
    a = pd.concat([pd.read_csv(p) for p in paths]).set_index("session")
    assert a.index.is_unique and set(a.index) == set(d.index)
    a = a.loc[d.index]
    for key in ["subject_id", "fold", "Group"]:
        assert a[key].equals(d[key])
    return a


def train_all(raw):
    weights = []
    locks = {}
    for classes in TASKS:
        task = "_".join(classes)
        d = raw[raw.fold.ge(0) & raw.Group.isin(classes)].set_index("session")
        assert (
            d.index.is_unique
            and set(d.cohort) == {"ADNI"}
            and d.groupby("subject_id").fold.nunique().max() == 1
        )
        cols = ["p_" + k for k in classes]
        paths = [DENSE / task / f"fold_{f}_predictions.csv" for f in range(5)]
        for f, path in enumerate(paths):
            assert set(pd.read_csv(path).fold) == {f}
        v = aligned(d, paths)[cols].values
        assert np.allclose(v.sum(1), 1)
        y = pd.Index(classes).get_indexer(d.Group)
        for name in NAMES:
            if name == "clinical":
                a = aligned(d, [BASE / task / f"fold_{f}_predictions.csv" for f in range(5)])
                c = softmax(a[["clinical_logit_" + k for k in classes]].values, axis=1)
            else:
                a = aligned(
                    d, [ROOT.parent / "tabular_hpo" / f"{task}_{name}_{f}.csv" for f in range(5)]
                )
                c = a[cols].values
            assert np.allclose(c.sum(1), 1)
            recipe = fit(v / v.sum(1, keepdims=True), c / c.sum(1, keepdims=True), y)
            weights.append(
                dict(task=task, clinical=name, prob=recipe["prob"], logit=recipe["logit"])
            )
            file = DEST / f"{task}_{name}.joblib"
            joblib.dump(recipe, file)
            locks[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        print("Fit", task, len(d), flush=True)
    pd.DataFrame(weights).to_csv(DEST / "mri_weights.csv", index=False)
    (DEST / "lock.json").write_text(json.dumps(locks, indent=2))


def main():
    os.umask(0o077)
    DEST.mkdir(exist_ok=True)
    raw = pd.read_csv(ROOT / "manifest.csv")
    if not (DEST / "lock.json").exists():
        train_all(raw)
    locks = json.loads((DEST / "lock.json").read_text())
    assert len(locks) == 12
    for file, digest in locks.items():
        assert hashlib.sha256((DEST / file).read_bytes()).hexdigest() == digest
    mri = pd.read_csv(DEST / "miriad_mri.csv").set_index("session")
    rows = []
    for cohort in ["ADNI", "OASIS3", "MIRIAD", "MIRIAD/longitudinal", "MIRIAD/vision_all"]:
        folder = DEST / cohort
        folder.mkdir(exist_ok=True, parents=True)
        for classes in TASKS:
            task = "_".join(classes)
            if cohort.startswith("MIRIAD") and task != "CN_Dementia":
                continue
            tab = pd.read_csv(OUT / cohort / f"{task}.csv")
            assert tab.session.is_unique and set(tab.subject_id).isdisjoint(
                raw.loc[raw.fold.ge(0), "subject_id"]
            )
            if cohort.startswith("MIRIAD"):
                a = mri.loc[tab.session].reset_index()
                assert a[KEYS].equals(tab[KEYS])
                if cohort == "MIRIAD":
                    assert a.visit.eq(1).all() and len(a) == 66
                tab[["dense__CN", "dense__Dementia"]] = a[["dense__CN", "dense__Dementia"]]

            def probs(key):
                p = tab[[key + "__" + k for k in classes]].values
                assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
                return p

            v = probs("dense")
            if cohort != "MIRIAD/vision_all":
                for name in NAMES:
                    recipe = joblib.load(DEST / f"{task}_{name}.joblib")
                    c = probs(name)
                    original = apply(probs("vision"), c, joblib.load(OUT / f"{task}_{name}.joblib"))
                    for method, p in apply(v, c, recipe).items():
                        key = name + "_" + method
                        np.testing.assert_allclose(original[method], probs(key), atol=1e-5)
                        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
                        tab[["dense_" + key + "__" + k for k in classes]] = p
            path = folder / f"{task}.csv"
            tab.to_csv(path, index=False)
            print("Scoring", cohort, task, len(tab), flush=True)
            for row in stats(path, paired=True):
                row["cohort"] = cohort
                key = row["model"]
                if key.startswith("dense_"):
                    match = key.removeprefix("dense_")
                    for suffix in ["delta", "lo", "hi"]:
                        row["vs_sfcn_" + suffix] = row.pop(match + "_" + suffix)
                        row["vs_tabular_" + suffix] = row[match.split("_")[0] + "_" + suffix]
                rows.append(row)
    s = pd.DataFrame(rows)
    assert s.model.str.startswith("dense_").sum() == 150
    s.to_csv(DEST / "statistics.csv", index=False)
    print("Finished", len(s), flush=True)


if __name__ == "__main__":
    main()
