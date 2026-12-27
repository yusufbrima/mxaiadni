"""Fit late fusion solely on matched, out-of-fold ADNI predictions."""

import os
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
import joblib
from mxai.models.clinical_encoder import ROOT, TASKS
from mxai.fusion.paired_fusion import OUT as BASE

OUT = BASE.parent / "fusion_study"
NAMES = ["clinical", "XGBoost", "TabPFN3.5"]


def logs(p):
    return np.log(p.clip(1e-7, 1))


def blend(v, c, w, mode):
    if mode == "prob":
        return w * v + (1 - w) * c
    return softmax(w * logs(v) + (1 - w) * logs(c), axis=1)


def fit(v, c, y):
    grid = np.linspace(0, 1, 41)
    result = {
        m: float(min(grid, key=lambda w: log_loss(y, blend(v, c, w, m)))) for m in ("prob", "logit")
    }
    result["stack"] = LogisticRegression(max_iter=500).fit(np.c_[logs(v), logs(c)], y)
    return result


def apply(v, c, recipe):
    a, b = v.max(1, keepdims=True), c.max(1, keepdims=True)
    return dict(
        equal=(v + c) / 2,
        confidence=(a * v + b * c) / (a + b),
        stack=recipe["stack"].predict_proba(np.c_[logs(v), logs(c)]),
        **{m: blend(v, c, recipe[m], m) for m in ("prob", "logit")},
    )


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    rows = []
    manifest = pd.read_csv(ROOT / "manifest.csv")
    for classes in TASKS:
        task = "_".join(classes)
        d = manifest[manifest.fold.ge(0) & manifest.Group.isin(classes)].set_index("session")
        assert (
            set(d.cohort) == {"ADNI"}
            and d.index.is_unique
            and d.groupby("subject_id").fold.nunique().max() == 1
        )

        def aligned(paths):
            data = pd.concat([pd.read_csv(p) for p in paths]).set_index("session")
            assert data.index.is_unique and set(data.index) == set(d.index)
            data = data.loc[d.index]
            for key in ("subject_id", "Group", "fold"):
                assert data[key].equals(d[key])
            return data

        paired = aligned([BASE / task / f"fold_{f}_predictions.csv" for f in range(5)])
        v = softmax(paired[["vision_logit_" + k for k in classes]].values, axis=1)
        y = pd.Index(classes).get_indexer(d.Group)
        for name in NAMES:
            if name == "clinical":
                c = softmax(paired[["clinical_logit_" + k for k in classes]].values, axis=1)
            else:
                pred = aligned(
                    [ROOT.parent / "tabular_hpo" / f"{task}_{name}_{f}.csv" for f in range(5)]
                )
                c = pred[["p_" + k for k in classes]].values
                c = c / c.sum(1, keepdims=True)
            recipe = fit(v, c, y)
            joblib.dump(recipe, OUT / f"{task}_{name}.joblib")
            print(task, name, recipe, flush=True)
            for f in range(5):
                ix = d.fold.values == f
                # Other OOF folds share base training participants with this fold.
                # These cross-fitted meta scores are diagnostic only.
                r = fit(v[~ix], c[~ix], y[~ix])
                for key, p in apply(v[ix], c[ix], r).items():
                    auc = roc_auc_score(
                        y[ix],
                        p[:, 1] if len(classes) == 2 else p,
                        multi_class="ovr",
                        average="macro",
                    )
                    rows.append(dict(task=task, branch=name, fold=f, method=key, auroc=auc))
    pd.DataFrame(rows).to_csv(OUT / "late_diagnostic.csv", index=False)


if __name__ == "__main__":
    main()
