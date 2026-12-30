"""Three-class paired evaluation on fixed five-predictor test cohorts."""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from mxai.evaluation.five_cache import CLASSES, DEST, N
from mxai.fusion.fusion_stats import auc_draws


def ci(x):
    return [x[0], *np.nanpercentile(x[1:], [2.5, 97.5])]


def run(co):
    d = pd.read_csv(N / "transfer" / f"{co}_index.csv")
    y = pd.Index(CLASSES).get_indexer(d.Group)
    ids, g = np.unique(d.subject_id, return_inverse=True)
    w = np.random.default_rng(43).multinomial(len(ids), np.ones(len(ids)) / len(ids), size=1000)
    w = np.vstack([np.ones(len(y)), w[:, g]])
    pred = dict(np.load(DEST / (co + ".npz")))
    assert np.array_equal(pred.pop("session"), d.session) and min(y) >= 0
    A = {}
    rows = []
    pairs = []
    obs = (y[:, None] == np.arange(3)).astype(float)
    support = w @ obs
    assert (support > 0).all()
    for model, p in pred.items():
        assert np.allclose(p.sum(1), 1)
        auc = auc_draws(y, p, w)
        assert abs(auc[0] - roc_auc_score(y, p, multi_class="ovr")) < 1e-6
        call = (p.argmax(1)[:, None] == np.arange(3)).astype(float)
        tp = w @ (call * obs)
        rec = tp / support
        f1 = (2 * tp / (w @ call + support)).mean(1)
        assert np.isclose(f1[0], f1_score(y, p.argmax(1), average="macro"))
        A[model] = {
            "AUROC": auc,
            "Macro F1": f1,
            "Balanced accuracy": rec.mean(1),
            "Dementia recall": rec[:, 2],
        }
        rows.append(
            [
                co,
                model,
                len(y),
                len(ids),
                *ci(auc),
                *ci(f1),
                *ci(rec.mean(1)),
                *rec[0],
                *tp[0].astype(int),
                *call.sum(0).astype(int),
            ]
        )
    for key in A:
        if not key.endswith("_refit"):
            continue
        refs = [key.replace("_refit", "_masked")]
        if not key.startswith("clinical"):
            refs += [
                "clinical_refit",
                key.split("_")[0] + "_mri",
                key.replace("_refit", "_original"),
            ]
        for ref in refs:
            for k, v in A[key].items():
                pairs.append([co, key, ref, k, *ci(v - A[ref][k])])
    pd.DataFrame(
        rows,
        columns="cohort model scans participants auc low high macro_f1 f1_low f1_high ba ba_low ba_high recall_CN recall_MCI recall_Dementia tp_CN tp_MCI tp_Dementia calls_CN calls_MCI calls_Dementia".split(),
    ).to_csv(DEST / (co + "_scores.csv"), index=False)
    pd.DataFrame(pairs, columns="cohort model reference metric delta low high".split()).to_csv(
        DEST / (co + "_paired.csv"), index=False
    )
    print("Validated", co, len(rows), flush=True)


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    for co in sys.argv[1:]:
        run(co)
