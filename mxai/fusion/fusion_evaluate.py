"""Frozen evaluation. No optimization or calibration is performed on test cohorts."""

import os
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import joblib
from mxai.fusion.fusion_adapt import features, CONDITIONS
from mxai.fusion.fusion_search import Joint, OUT, ROOT, TASKS
from mxai.fusion.fusion_late import apply, NAMES
from mxai.fusion.paired_fusion import load_paired
from mxai.models.clinical_encoder import FEATURES
from mxai.models.medicalnet_vision import load_vision
from mxai.models.sfcn_ukb import prepare, UKBSFCN
from mxai.training.fit_binary_tabular import load_models, predict
from mxai.training.tune_tabular import candidates, arrays

MIRIAD = Path("/mnt/adni/MIRIAD/imaging_audit")


class Images(torch.utils.data.Dataset):
    def __init__(self, d):
        self.paths = d.processed_path.to_list()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = sitk.GetArrayFromImage(sitk.ReadImage(self.paths[i], sitk.sitkFloat32))
        assert a.shape == (128, 128, 128) and np.isfinite(a).all()
        return torch.from_numpy(a)[None]


@torch.no_grad()
def encode(d, dense):
    stem = UKBSFCN().feature_extractor[:4].cuda().eval()
    loader = torch.utils.data.DataLoader(Images(d), batch_size=4, num_workers=3)
    chunks = []
    dp = {key: [] for key in dense}
    for i, x in enumerate(loader):
        x = x.cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            chunks.append(stem(prepare(x).contiguous(memory_format=torch.channels_last_3d)).cpu())
        for key, model in dense.items():
            dp[key].append(model(x).softmax(1).cpu().numpy())
        if i % 25 == 0:
            print("MRI", i * 4, len(d), flush=True)
    return torch.cat(chunks), {key: np.concatenate(v) for key, v in dp.items()}


@torch.no_grad()
def neural(task, classes, frame, maps):
    checkpoint = torch.load(OUT / task / "locked.pt", map_location="cpu", weights_only=True)
    assert tuple(checkpoint["classes"]) == classes and checkpoint["features"] == FEATURES
    net = Joint(len(classes), checkpoint["recipe"])
    net.load_state_dict(checkpoint["joint"])
    net.cuda().eval()
    original = load_paired(classes).cuda()
    adapted = load_paired(classes)
    adapted.load_state_dict(checkpoint["branches"])
    adapted.cuda().eval()
    x = torch.tensor(frame.reindex(columns=FEATURES).values, dtype=torch.float32, device="cuda")

    def embed(model):
        rows = [
            features(model, maps[j : j + 32].cuda(), x[j : j + 32]) for j in range(0, len(x), 32)
        ]
        return [torch.cat(col) for col in zip(*rows)]

    v, c, vl, cl = embed(original)
    predictions = dict(vision=vl, clinical=cl, baseline=original.fuse(v, c))
    args = embed(adapted)
    for key in CONDITIONS:
        predictions["joint_" + key] = net(*args, condition=key)
    return {key: p.softmax(1).cpu().numpy() for key, p in predictions.items()}


def save(folder, frame, classes, models):
    tab = frame[["subject_id", "session", "Group"]].copy()
    for name, p in models.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
        for i, k in enumerate(classes):
            tab[name + "__" + k] = p[:, i]
    tab.to_csv(folder / ("_".join(classes) + ".csv"), index=False)


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    lock = OUT / "lock.json"
    for file, digest in json.loads(lock.read_text()).items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest
    raw = pd.read_csv(ROOT / "manifest.csv")
    dev = raw[raw.fold.ge(0)]
    settings = json.loads((ROOT.parent / "tabular_hpo" / "selected.json").read_text())
    for cohort in ["ADNI", "OASIS3", "MIRIAD"]:
        folder = OUT / cohort
        folder.mkdir(exist_ok=True)
        if (folder / "complete").exists():
            assert (folder / "complete").read_text() == lock.read_text()
            continue
        print(cohort, flush=True)
        if cohort == "MIRIAD":
            d = pd.read_csv(MIRIAD / "vision_visits.csv")
            paired = pd.read_csv(MIRIAD / "multimodal_visits.csv").set_index("session")
            assert set(paired.index) <= set(d.session)
        else:
            d = raw[raw.cohort.eq(cohort) & raw.fold.lt(0)].copy()
            assert set(d.split) == ({"test"} if cohort == "ADNI" else {"external"})
        d = d.reset_index(drop=True)
        assert len(d) == dict(ADNI=199, OASIS3=832, MIRIAD=473)[cohort]
        assert d.session.is_unique
        for col in ["session", "subject_id", "processed_path"]:
            assert set(d[col]).isdisjoint(dev[col])
        dense = {}
        if cohort in ("ADNI", "OASIS3"):
            for classes in TASKS:
                sessions = dev[dev.Group.isin(classes)].session
                dense[classes] = (
                    load_vision("dense_tuned", classes, "development", training_sessions=sessions)
                    .cuda()
                    .eval()
                )
        maps, dp = encode(d, dense)
        del dense
        for classes in TASKS:
            if cohort == "MIRIAD" and classes != ("CN", "Dementia"):
                continue
            task = "_".join(classes)
            frame = d[d.Group.isin(classes)].copy()
            tr = dev[dev.Group.isin(classes)]
            if cohort == "MIRIAD":
                frame = frame.drop(columns=["MMSE"]).join(
                    paired[["AGE", "Female", "MMSE", "Group", "subject_id"]],
                    on="session",
                    rsuffix="_pair",
                )
                ix = frame.session.isin(paired.index)
                for key in ["Group", "subject_id"]:
                    assert (frame.loc[ix, key] == frame.loc[ix, key + "_pair"]).all()
            models = neural(task, classes, frame, maps[frame.index.to_numpy()])
            if cohort in ("ADNI", "OASIS3"):
                models["dense"] = dp[classes][frame.index]
            if cohort == "MIRIAD":
                for label, keep in [("all", frame.visit > 0), ("baseline", frame.visit == 1)]:
                    sub = folder / ("vision_" + label)
                    sub.mkdir(exist_ok=True)
                    save(sub, frame[keep], classes, {"vision": models["vision"][keep]})
                models = {k: p[ix] for k, p in models.items()}
                frame = frame[ix].copy()
                assert len(frame) == 234
            if task == "CN_Dementia":
                models.update(predict(*load_models(), frame.reindex(columns=FEATURES)))
            else:
                x, y, z, _ = arrays(tr, frame, classes)
                for name in NAMES[1:]:
                    models[name] = next(candidates(name, [settings[task][name]], x, y, z))
            for name in NAMES:
                recipe = joblib.load(OUT / f"{task}_{name}.joblib")
                for method, p in apply(models["vision"], models[name], recipe).items():
                    models[name + "_" + method] = p
            if cohort == "MIRIAD":
                keep = frame.visit == 1
                assert keep.sum() == 66
                target = folder / "longitudinal"
                target.mkdir(exist_ok=True)
                save(target, frame, classes, models)
                models = {k: p[keep] for k, p in models.items()}
                frame = frame[keep]
            save(folder, frame, classes, models)
            print(cohort, task, len(frame), flush=True)
        (folder / "complete").write_text(lock.read_text())


if __name__ == "__main__":
    main()
