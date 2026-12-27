"""Fit and persist the selected ADNI CN/Dementia classifiers without external data."""

import os

os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
from mxai.evaluation.benchmark_tabular import (
    FEATURES,
    ROOT,
    WEIGHTS,
    SHA,
    XGBClassifier,
    TabPFNClassifier,
)
from tabpfn.model_loading import save_fitted_tabpfn_model, load_fitted_tabpfn_model
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
import numpy as np
import pandas as pd
import hashlib, json, joblib

CLASSES = ["CN", "Dementia"]
HPO = ROOT.parent / "tabular_hpo"
OUT = ROOT.parent / "tabular_fitted" / "CN_Dementia"
FILES = ["preprocess.joblib", "xgboost.ubj", "context.tabpfn_fit"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_models():
    record = json.loads((OUT / "development.json").read_text())
    assert record["classes"] == CLASSES and record["features"] == FEATURES
    assert digest(WEIGHTS) == SHA == record["weights"]
    for f in FILES:
        assert digest(OUT / f) == record["files"][f]
    xgb = XGBClassifier(n_jobs=1)
    xgb.load_model(OUT / FILES[1])
    tab = load_fitted_tabpfn_model(OUT / FILES[2], device="cuda")
    return joblib.load(OUT / FILES[0]), {"XGBoost": xgb, "TabPFN3.5": tab}


def predict(proc, models, frame):
    x = proc.transform(frame[FEATURES]).astype("float32")
    assert np.isfinite(x).all()
    result = {}
    for key, m in models.items():
        assert np.array_equal(m.classes_, [0, 1])
        p = m.predict_proba(x)
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
        result[key] = p
    return result


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    assert digest(WEIGHTS) == SHA
    params = json.loads((HPO / "selected.json").read_text())["CN_Dementia"]
    for key, setting in params.items():
        df = pd.read_csv(HPO / f"{key}_choices.csv")
        assert setting == json.loads(
            df.loc[df.task.eq("CN_Dementia") & df.outer.eq(-1), "parameters"].item()
        )
    d = pd.read_csv(ROOT / "manifest.csv")
    tr = d[d.fold.ge(0) & d.Group.isin(CLASSES)]
    assert set(tr.cohort) == {"ADNI"} and set(tr.split) == {"train", "val"}
    assert set(tr.subject_id).isdisjoint(d.loc[d.fold.lt(0), "subject_id"])
    assert tr.session.is_unique and len(tr) == 1166 and tr.subject_id.nunique() == 437
    proc = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    x = proc.fit_transform(tr[FEATURES]).astype("float32")
    y = pd.Index(CLASSES).get_indexer(tr.Group)
    models = {
        "XGBoost": XGBClassifier(
            **params["XGBoost"], n_jobs=1, random_state=42, tree_method="hist"
        ),
        "TabPFN3.5": TabPFNClassifier(
            **params["TabPFN3.5"], model_path=WEIGHTS, device="cuda", random_state=42
        ),
    }
    for name, m in models.items():
        m.fit(x, y)
        print(name, "fitted", len(x), flush=True)
    probe = tr[FEATURES].iloc[:24].copy()
    probe.loc[:, ["PTEDUCAT", "APOE4", "DIGITSCOR", "TRABSCOR"]] = np.nan
    before = predict(proc, models, probe)
    joblib.dump(proc, OUT / FILES[0])
    models["XGBoost"].save_model(OUT / FILES[1])
    save_fitted_tabpfn_model(models["TabPFN3.5"], OUT / FILES[2])
    record = dict(
        classes=CLASSES,
        features=FEATURES,
        params=params,
        weights=SHA,
        scope="development",
        sessions=len(tr),
        participants=tr.subject_id.nunique(),
        counts=tr.Group.value_counts().to_dict(),
        training_digest=hashlib.sha256("\n".join(sorted(tr.session)).encode()).hexdigest(),
        files={name: digest(OUT / name) for name in FILES},
    )
    (OUT / "development.json").write_text(json.dumps(record, indent=2))
    after = predict(*load_models(), probe)
    for key in models:
        print(key, "reload max delta", abs(after[key] - before[key]).max())
        np.testing.assert_allclose(after[key], before[key], atol=1e-6)
    print(record["counts"])


if __name__ == "__main__":
    main()
