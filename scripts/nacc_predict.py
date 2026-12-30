"""Stream frozen three-class SFCN predictions. Fit stacking weights on ADNI OOF data only."""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mxai.config import RESULTS_DIR
from mxai.models.medicalnet_vision import load_vision

root = Path("/mnt/adni/NACC/202609")
out = root / "evaluation"
foundation = RESULTS_DIR / "revision/foundation"
weights = RESULTS_DIR / "revision/vision_reference/sfcn/CN_MCI_Dementia/optimized"
classes = ("CN", "MCI", "Dementia")
probs = ["p_" + c for c in classes]
features = ["AGE", "PTEDUCAT", "APOE4", "Female", "TRABSCOR"]


def fit():
    d = pd.read_csv(foundation / "manifest.csv")
    train = d[d.fold.ge(0)]
    assert set(train.cohort) == {"ADNI"} and set(train.split).isdisjoint({"test", "external"})
    oof = pd.concat([pd.read_csv(weights / f"fold_{i}_predictions.csv") for i in range(5)])
    joined = train.merge(oof, on=["subject_id", "session", "Group", "fold"], validate="1:1")
    assert len(joined) == len(train) == len(oof)
    x = joined.dropna(subset=features + probs)
    w = 1 / x.groupby("subject_id").session.transform("size")
    w /= w.mean()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    clf.fit(
        x[probs + features],
        pd.Index(classes).get_indexer(x.Group),
        standardscaler__sample_weight=w,
        logisticregression__sample_weight=w,
    )
    assert list(clf.classes_) == [0, 1, 2]
    joblib.dump(clf, out / "adni_stack.joblib")
    meta = dict(
        classes=classes,
        features=features,
        training_scans=len(x),
        training_participants=x.subject_id.nunique(),
        scope="ADNI development",
        hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                weights / "development.pt",
                foundation / "manifest.csv",
                *sorted(weights.glob("fold_*_predictions.csv")),
            ]
        },
    )
    (out / "lock.json").write_text(json.dumps(meta, indent=2))
    print("ADNI stack", len(x), x.subject_id.nunique(), flush=True)
    return train.session


@torch.inference_mode()
def main():
    os.umask(0o077)
    assert root.parents[1].is_mount()
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    model = load_vision("sfcn_tuned", classes, "development", training_sessions=fit()).eval()
    if os.getenv("NACC_GPU"):
        assert torch.cuda.is_available()
        model.cuda()
        print("GPU:", torch.cuda.get_device_name(0))
    candidates = set(pd.read_csv(root / "manifests/harmonized_labeled.csv").image)
    file = out / "mri_gpu.csv"
    if "compare" in sys.argv:
        ref = pd.read_csv(file).head(5)
        for _, r in ref.iterrows():
            a = sitk.GetArrayFromImage(
                sitk.ReadImage(str(root / "processed_gpu" / (r.image + ".nii")), sitk.sitkFloat32)
            )
            p = model(torch.from_numpy(a)[None, None].cuda()).softmax(1)[0].cpu().numpy()
            diff = abs(p - r[probs].to_numpy(float)).max()
            print("max prediction difference", diff)
            assert diff < 0.001
        return
    done = set(pd.read_csv(file).image) if file.exists() else set()
    with file.open("a", buffering=1) as stream:
        writer = csv.writer(stream)
        if not file.stat().st_size:
            writer.writerow(["image", *probs])
        while done != candidates:
            ready = sorted(
                {p.stem for p in (root / "processed_gpu").glob("I*.nii")} & candidates - done
            )
            for image in ready:
                a = sitk.GetArrayFromImage(
                    sitk.ReadImage(str(root / "processed_gpu" / f"{image}.nii"), sitk.sitkFloat32)
                )
                assert a.shape == (128,) * 3 and np.isfinite(a).all()
                p = (
                    model(torch.from_numpy(a)[None, None].to(next(model.parameters()).device))
                    .softmax(1)[0]
                    .cpu()
                    .numpy()
                )
                assert np.isfinite(p).all() and abs(p.sum() - 1) < 1e-5
                writer.writerow([image, *p.tolist()])
                done.add(image)
                if len(done) <= 3 or len(done) % 50 == 0:
                    print("Scored", len(done), flush=True)
            if not ready:
                if (root / "processing_gpu.tsv").exists():
                    states = dict(csv.reader(open(root / "processing_gpu.tsv"), delimiter="\t"))
                    if candidates <= states.keys() and all(
                        states[i].startswith("error") for i in candidates - done
                    ):
                        raise RuntimeError("Missing processed volumes, see processing_gpu.tsv")
                time.sleep(10)
    print("Predictions complete", len(done))


if __name__ == "__main__":
    main()
