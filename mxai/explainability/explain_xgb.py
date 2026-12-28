"""Reproduce the locked three-class clinical predictions before plotting TreeSHAP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def compute() -> dict[str, dict[str, np.ndarray]]:
    """Return raw features, TreeSHAP contributions and inverse visit counts by cohort."""
    root = Path("results/revision")
    task = "CN_MCI_Dementia"
    features = json.loads((root / "foundation/schema.json").read_text())["features"]["all"]
    data = pd.read_csv(root / "foundation/manifest.csv")
    # Negative folds are held out. Fit both preprocessing steps on development visits only.
    train = data[data.fold.ge(0)]
    assert set(train.cohort) == {"ADNI"}
    prep = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    params = json.loads((root / "tabular_hpo/selected.json").read_text())[task]["XGBoost"]
    model = xgb.XGBClassifier(**params, n_jobs=1, random_state=42, tree_method="hist")
    classes = pd.Index(task.split("_"))
    model.fit(
        prep.fit_transform(train[features]).astype("float32"), classes.get_indexer(train.Group)
    )
    output = {}
    for cohort in ["ADNI", "OASIS3"]:
        pred = pd.read_csv(root / "fusion_study" / cohort / (task + ".csv"))
        df = data[data.cohort.eq(cohort)].set_index("session").loc[pred.session]
        assert not set(train.subject_id).intersection(df.subject_id)
        z = prep.transform(df[features]).astype("float32")
        expected = pred[["XGBoost__" + c for c in classes]].values
        predicted = model.predict_proba(z)
        print(cohort, len(df), "maximum probability difference", abs(expected - predicted).max())
        np.testing.assert_allclose(expected, predicted, atol=1e-6, rtol=0)
        contrib = model.get_booster().predict(xgb.DMatrix(z), pred_contribs=True)
        np.testing.assert_allclose(contrib.sum(2), model.predict(z, output_margin=True), atol=3e-6)
        # The final column is the baseline. The plotting API expects visit x feature x class.
        sh = contrib[:, :, :-1].transpose(0, 2, 1)
        # Each participant contributes total weight one across all their visits.
        weight = 1 / df.groupby("subject_id").Group.transform("size")
        output[cohort] = {"values": df[features].values, "sh": sh, "weight": weight.values}
    return output


if __name__ == "__main__":
    from mxai.explainability.revision_plots import clinical

    cohorts = compute()
    order = clinical("ADNI", "_xgb", "ADNI", cohorts["ADNI"])
    clinical("OASIS3", "_xgb_oasis3", "OASIS-3", cohorts["OASIS3"], order=order)
