"""Consistency checks against prior runs and independently calculated bootstrap statistics."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from mxai.fusion.fusion_stats import auc_draws, OUT

for path in (OUT / "ADNI").glob("*.csv"):
    p = pd.read_csv(path).set_index("session")
    ref = (
        pd.read_csv(
            OUT.parent / "vision_reference" / "adni_test" / (path.stem + "_predictions.csv")
        )
        .set_index("session")
        .loc[p.index]
    )
    classes = path.stem.split("_")
    y = pd.Index(classes).get_indexer(p.Group)
    assert np.array_equal(y, ref.y_true)
    v = p[["vision__" + k for k in classes]].values
    np.testing.assert_allclose(v, ref[["p_" + k for k in classes]].values, atol=0.002)
    # Include ties to check weighted concordance.
    q = np.round(v, 1)
    w = np.random.default_rng(1).poisson(1, (8, len(q)))
    expected = [
        np.mean([roc_auc_score(y == k, q[:, k], sample_weight=b) for k in range(len(classes))])
        for b in w
    ]
    np.testing.assert_allclose(auc_draws(y, q, w), expected)
    print(path.stem, "ADNI parity and weighted AUROC OK")

for cohort in ("ADNI", "OASIS3", "MIRIAD"):
    folder = OUT / cohort
    if not (folder / "complete").is_file():
        continue
    for path in folder.rglob("*.csv"):
        d = pd.read_csv(path)
        assert d.session.is_unique
        for model in {k.split("__")[0] for k in d if "__" in k}:
            p = d.filter(regex="^" + model + "__").values
            assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
        if cohort == "MIRIAD" and path.parent == folder:
            for name, sub in [
                ("XGBoost", "XGBoost"),
                ("TabPFN3.5", "TabPFN3.5"),
                ("clinical", "clinical_neural"),
            ]:
                old = (
                    pd.read_csv("/mnt/adni/MIRIAD/evaluation/" + sub + "/baseline_predictions.csv")
                    .set_index("session")
                    .loc[d.session]
                )
                np.testing.assert_allclose(d[name + "__Dementia"], old.p_Dementia, atol=0.002)
    print(cohort, "prediction checks passed")
