"""Locked development SFCN classifiers on independent ADNI test MRI only."""

import hashlib
import pandas as pd
import torch
from mxai.models.clinical_encoder import TASKS
from mxai.data.foundation_data import FoundationDataset
from mxai.models.medicalnet_vision import load_vision
from mxai.models.sfcn_ukb import OUT, prepare, descriptors
from mxai.evaluation.evaluation import evaluate_scans


@torch.inference_mode()
def main():
    train, test = [
        FoundationDataset.for_clinical(split, scope="development", modality="vision")
        for split in ("train", "test")
    ]
    d = test.df
    assert set(d.cohort) == {"ADNI"} and set(d.split) == {"test"} and set(d.fold) == {-1}
    assert len(d) == 199 and d.subject_id.nunique() == 61 and d.session.is_unique
    for col in ("subject_id", "session", "processed_path"):
        assert set(d[col]).isdisjoint(train.df[col])
    out = OUT / "adni_test"
    out.mkdir(exist_ok=True)
    models = {}
    hashes = {}
    for classes in TASKS:
        sessions = train.df.loc[train.df.Group.isin(classes), "session"]
        model = load_vision("sfcn_tuned", classes, "development", training_sessions=sessions)
        models[classes] = model.to(device="cuda", memory_format=torch.channels_last_3d).eval()
        path = OUT / "sfcn" / "_".join(classes) / "optimized" / "development.pt"
        hashes[classes] = hashlib.sha256(path.read_bytes()).hexdigest()
    stem = models[TASKS[0]].encoder.backbone.feature_extractor[:4]
    for model in models.values():
        for key, val in model.encoder.backbone.feature_extractor[:4].state_dict().items():
            assert torch.equal(val, stem.state_dict()[key])
    probs = {c: [] for c in TASKS}
    for x, y in torch.utils.data.DataLoader(test, batch_size=4, num_workers=3, shuffle=False):
        v = prepare(x.cuda()).contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", dtype=torch.float16):
            shared = stem(v)
        for classes, model in models.items():
            enc = model.encoder
            with torch.autocast("cuda", dtype=torch.float16):
                h = enc.backbone.feature_extractor[4](shared)
                z = enc.backbone.feature_extractor[5](h)
            feat = descriptors(h.float(), z.float())[enc.projection.mode]
            probs[classes].append(model.head(enc.projection(feat)).softmax(1).cpu())
    reports = []
    for classes in TASKS:
        task = "_".join(classes)
        mask = d.Group.isin(classes)
        frame = d[mask]
        y = pd.Index(classes).get_indexer(frame.Group)
        p = torch.cat(probs[classes]).numpy()[mask.values]
        result = evaluate_scans(
            frame,
            "subject_id",
            classes,
            y,
            p.argmax(1),
            p,
            "sfcn_tuned_" + task,
            out / f"{task}_results.csv",
            n_bootstrap=2000,
        )
        reports.append(result.assign(Task=task, Checkpoint_SHA256=hashes[classes]))
        path = out / f"{task}_predictions.csv"
        pred = pd.read_csv(path)
        pred.insert(1, "session", frame.session.values)
        pred.to_csv(path, index=False)
    pd.concat(reports).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
