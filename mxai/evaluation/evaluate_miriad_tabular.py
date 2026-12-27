"""External missing-feature evaluation. Never fit or modify a model."""

import hashlib
import json
import os
import numpy as np
import pandas as pd
import torch
from mxai.models.clinical_encoder import FEATURES, ROOT, OUT, load_clinical
from mxai.data.build_miriad_tabular import ROOT as MIRIAD
from mxai.evaluation.evaluation import evaluate_scans
from sklearn.metrics import confusion_matrix, roc_auc_score

CLASSES = ("CN", "Dementia")
CHECKPOINT = OUT / "CN_Dementia/development.pt"
DATA = MIRIAD / "tabular"
REPORT = MIRIAD / "evaluation" / "clinical_neural"
ABSENT = {"PTEDUCAT", "APOE4", "DIGITSCOR", "TRABSCOR"}


@torch.inference_mode()
def main():
    os.umask(0o077)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    train = pd.read_csv(ROOT / "manifest.csv")
    train = train[train.fold.ge(0) & train.Group.isin(CLASSES)]
    assert set(train.split) == {"train", "val"} and set(train.cohort) == {"ADNI"}
    model = load_clinical(CLASSES, "development", training_sessions=train.session)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    schema = json.loads((DATA / "schema.json").read_text())
    assert schema["classes"] == list(CLASSES)
    assert set(FEATURES) == set(schema["features"]) | ABSENT
    for name, sha in schema["source_sha256"].items():
        assert hashlib.sha256((MIRIAD / name).read_bytes()).hexdigest() == sha
    d = pd.read_csv(DATA / "longitudinal.csv")
    assert d.session.is_unique and d.split.eq("external").all() and d.cohort.eq("MIRIAD").all()
    assert d.Group.map({"CN": 0, "Dementia": 1}).eq(d.target).all()
    assert d.Female.isin([0, 1]).all() and d.MMSE.between(0, 30).all()
    base = d[d.visit == 1]
    pd.testing.assert_frame_equal(base.reset_index(drop=True), pd.read_csv(DATA / "baseline.csv"))
    assert len(base) == base.subject_id.nunique() == 69 and len(d) == 268
    x = d.reindex(columns=FEATURES)
    assert x[list(ABSENT)].isna().all().all() and x.AGE.isna().sum() == 5
    z = torch.tensor(x.to_numpy(dtype=np.float32))
    probs = model(z).softmax(1)
    explicit = torch.where(z.isnan(), model.encoder.median, z)
    torch.testing.assert_close(probs, model(explicit).softmax(1))
    p = probs.numpy()
    REPORT.mkdir(parents=True, exist_ok=True)
    result = []
    for scope, v in [
        ("baseline", base),
        ("baseline_complete", base.dropna(subset=["AGE"])),
        ("longitudinal", d),
    ]:
        y = v.target.to_numpy()
        q = p[v.index]
        pred = q.argmax(1)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        r = evaluate_scans(
            v,
            "subject_id",
            CLASSES,
            y,
            pred,
            q,
            "clinical_neural",
            REPORT / f"{scope}_results.csv",
            n_bootstrap=2000,
        )
        assert np.isclose(r.loc[r.Metric == "AUROC", "Point_Est"].item(), roc_auc_score(y, q[:, 1]))
        print(scope, cm.tolist(), flush=True)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(REPORT / f"{scope}_confusion.csv")
        path = REPORT / f"{scope}_predictions.csv"
        saved = pd.read_csv(path)
        saved.insert(1, "session", v.session.values)
        saved.to_csv(path, index=False)
        result.append(r.assign(sample=scope).rename(columns={"Scans": "Assessments"}))
    assert digest == hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    pd.concat(result).to_csv(REPORT / "summary.csv", index=False)
    (REPORT / "protocol.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(CHECKPOINT),
                sha256=digest,
                class_order=CLASSES,
                features=FEATURES,
                missing=sorted(ABSENT),
                decision="argmax",
                primary="baseline",
                adni_medians=dict(zip(FEATURES, model.encoder.median.tolist())),
                source_sha256=schema["source_sha256"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
