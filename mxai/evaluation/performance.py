"""Three-class ADNI validation selection, then locked internal and external scoring."""

import json
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from mxai.data.adni_data import ADNIMultiDataset
from mxai.config import RESULTS_DIR as ROOT
from mxai.evaluation.evaluation import evaluate_scans
from mxai.models.model import MultimodalADNI
from mxai.util import preprocess_adni, preprocess_oasis3_inference

OUT = ROOT / "revision" / "performance"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.inference_mode()
def frozen(frame, x, classes):
    # Explicit historical epoch 20 comparator. No claim of validation optimality.
    ckpt = torch.load(ROOT / "checkpoint_cross_attn.pt", map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == 20
    model = MultimodalADNI(
        n_tabular_features=x.shape[1],
        fusion="cross_attn",
        num_classes=len(classes),
        img_embed_dim=128,
        tab_embed_dim=64,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    dataset = ADNIMultiDataset(
        dataframe=frame, tabular_features=x, classes=classes, paths=frame.processed_path
    )
    out = []
    for i, (image, tab, _) in enumerate(DataLoader(dataset, batch_size=8, num_workers=4)):
        logits = model(image.to(DEVICE), tab.to(DEVICE))
        out.append(logits.softmax(1).cpu().numpy())
        if i % 30 == 0:
            print("MRI batches", i + 1, "of", (len(frame) + 7) // 8)
    return np.vstack(out)


def metrics(y, p):
    pred = p.argmax(1)
    return [
        accuracy_score(y, pred),
        balanced_accuracy_score(y, pred),
        f1_score(y, pred, average="macro"),
    ]


def select(train, val):
    # The preprocessing API requires two holdout arguments. Both use validation here.
    data = preprocess_adni(train, val, val)
    x, y = data["X_train"], data["y_train"]
    xv, yv = data["X_val"], data["y_val"]
    le = data["label_encoder"]
    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=24, n_jobs=4, random_state=42
        ),
        "boost": HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=7,
            learning_rate=0.05,
            l2_regularization=5,
            early_stopping=False,
            random_state=42,
        ),
        "svm": SVC(C=1, probability=True, random_state=42),
    }
    w = 1 / train.groupby("PTID").PTID.transform("size").to_numpy()
    for name, estimator in models.items():
        estimator.fit(x, y, sample_weight=w / w.mean())
        print(name, metrics(yv, estimator.predict_proba(xv)))
    clinical = np.mean([m.predict_proba(xv) for m in models.values()], axis=0)
    base = frozen(val, xv, le.classes_)
    rows = []
    for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
        scores = metrics(yv, (1 - a) * base + a * clinical)
        rows.append([a, *scores, np.mean(scores)])
    table = pd.DataFrame(
        rows,
        columns=["clinical_fraction", "accuracy", "balanced_accuracy", "macro_f1", "mean_score"],
    )
    print(table)
    table.to_csv(OUT / "validation.csv", index=False)
    # Select among multimodal candidates, retaining the standalone clinical comparator.
    a = float(table.iloc[:-1].sort_values("mean_score", ascending=False).iloc[0, 0])
    joblib.dump((models, le, data["fitted"]), OUT / "model.joblib")
    (OUT / "selection.json").write_text(json.dumps({"clinical_fraction": a, "frozen_epoch": 20}))
    return a


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "train_split.csv")
    val = pd.read_csv(ROOT / "val_split.csv")
    if not (OUT / "selection.json").exists():
        select(train, val)
    a = json.loads((OUT / "selection.json").read_text())["clinical_fraction"]
    models, le, fitted = joblib.load(OUT / "model.joblib")
    for cohort, file, key in [
        ("adni", "test_split.csv", "PTID"),
        ("oasis3", "OASIS3_Combined_Multimodal.csv", "subject_id"),
    ]:
        frame = pd.read_csv(ROOT / file)
        if cohort == "adni":
            assert not set(frame.PTID).intersection(set(train.PTID) | set(val.PTID))
        data = preprocess_oasis3_inference(frame, fitted=fitted, label_encoder=le)
        x, y = data["X"], data["y"]
        clinical = np.mean([m.predict_proba(x) for m in models.values()], axis=0)
        base = frozen(frame, x, le.classes_)
        for name, p in [
            ("cross_attn", base),
            ("clinical", clinical),
            ("blend", (1 - a) * base + a * clinical),
        ]:
            evaluate_scans(
                frame,
                key,
                le.classes_,
                y,
                p.argmax(1),
                p,
                name,
                OUT / f"{name}_results_{cohort}.csv",
            )


if __name__ == "__main__":
    main()
