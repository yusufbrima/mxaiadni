"""Load saved binary ADNI classifiers for MIRIAD missing-feature evaluation."""

import os, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from mxai.training.fit_binary_tabular import OUT, CLASSES, FEATURES, digest, load_models, predict
from mxai.data.build_miriad_tabular import ROOT
from mxai.evaluation.evaluation import evaluate_scans

DATA = ROOT / "tabular"
DEST = ROOT / "evaluation"


def report(job):
    name, scope, d, p = job
    out = DEST / name
    out.mkdir(exist_ok=True)
    y = d.target.to_numpy()
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    path = out / f"{scope}_results.csv"
    r = evaluate_scans(d, "subject_id", CLASSES, y, pred, p, name, path, n_bootstrap=2000)
    assert np.isclose(r.loc[r.Metric == "AUROC", "Point_Est"].item(), roc_auc_score(y, p[:, 1]))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out / f"{scope}_confusion.csv")
    path = out / f"{scope}_predictions.csv"
    saved = pd.read_csv(path)
    saved.insert(1, "session", d.session.values)
    saved.to_csv(path, index=False)
    return r.assign(sample=scope).rename(columns={"Scans": "Assessments"})


def main():
    os.umask(0o077)
    schema = json.loads((DATA / "schema.json").read_text())
    assert schema["classes"] == CLASSES
    for name, sha in schema["source_sha256"].items():
        assert digest(ROOT / name) == sha
    record = json.loads((OUT / "development.json").read_text())
    proc, models = load_models()
    missing = ["PTEDUCAT", "APOE4", "DIGITSCOR", "TRABSCOR"]
    assert set(schema["features"]) == set(FEATURES) - set(missing)
    jobs = []
    for scope, n in [("baseline", 69), ("baseline_complete", 68), ("longitudinal", 268)]:
        d = pd.read_csv(DATA / f"{scope}.csv")
        assert d.split.eq("external").all() and d.cohort.eq("MIRIAD").all()
        assert (
            len(d) == n
            and d.session.is_unique
            and d.Group.map(dict(zip(CLASSES, [0, 1]))).eq(d.target).all()
        )
        if scope.startswith("baseline"):
            assert d.subject_id.is_unique and d.visit.eq(1).all()
        x = d.reindex(columns=FEATURES)
        assert x[missing].isna().all().all()
        p = predict(proc, models, x)
        for name, q in p.items():
            ref = pd.read_csv(DEST / "clinical_neural" / f"{scope}_predictions.csv")
            assert ref.session.equals(d.session) and ref.y_true.equals(d.target)
            print(
                name,
                scope,
                confusion_matrix(d.target, q.argmax(1)).tolist(),
                roc_auc_score(d.target, q[:, 1]),
                flush=True,
            )
            jobs.append((name, scope, d, q))
    with ThreadPoolExecutor(2) as pool:
        full = pd.concat(pool.map(report, jobs))
    for name, rows in full.groupby("Model"):
        rows.to_csv(DEST / name / "summary.csv", index=False)
        (DEST / name / "protocol.json").write_text(
            json.dumps(
                dict(
                    files=record["files"],
                    features=FEATURES,
                    missing=missing,
                    medians=dict(zip(FEATURES, proc[0].statistics_)),
                    parameters=record["params"][name],
                    source_sha256=schema["source_sha256"],
                    primary="baseline",
                    decision="argmax",
                ),
                indent=2,
            )
        )
    full = pd.concat([full, pd.read_csv(DEST / "clinical_neural/summary.csv")])
    full.to_csv(DEST / "comparison.csv", index=False)
    print(
        full.pivot(index=["Model", "sample"], columns="Metric", values="Point_Est")[
            ["Accuracy", "Balanced Accuracy", "Macro F1", "AUROC"]
        ].to_string()
    )
    assert all(digest(OUT / f) == sha for f, sha in record["files"].items())


if __name__ == "__main__":
    main()
