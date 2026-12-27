"""Recompute baseline accuracy and exact 95% binomial CIs from saved predictions."""

from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
import pandas as pd
import numpy as np
from mxai.data.build_miriad_tabular import ROOT

out = ROOT / "evaluation"
base = pd.read_csv(ROOT / "tabular/baseline.csv")
assert len(base) == base.subject_id.nunique() == 69
summary = pd.read_csv(out / "comparison.csv")
rows = []
for name in ["XGBoost", "TabPFN3.5", "clinical_neural"]:
    d = pd.read_csv(out / name / "baseline_predictions.csv")
    assert d.session.equals(base.session) and d.y_true.equals(base.target)
    assert (d.y_pred == d[["p_CN", "p_Dementia"]].values.argmax(1)).all()
    n = int((d.y_pred == d.y_true).sum())
    low, high = binomtest(n, len(d)).proportion_ci(method="exact")
    auc = roc_auc_score(d.y_true, d.p_Dementia)
    ref = summary[(summary.Model == name) & (summary["sample"] == "baseline")].set_index("Metric")
    np.testing.assert_allclose([n / len(d), auc], ref.loc[["Accuracy", "AUROC"], "Point_Est"])
    rows.append(
        dict(
            model=name,
            correct=n,
            total=len(d),
            accuracy=n / len(d),
            lower95=low,
            upper95=high,
            auroc=auc,
        )
    )
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(out / "baseline_exact.csv", index=False)
print("MMSE alone AUROC", roc_auc_score(base.target, -base.MMSE))
