"""Reload the selected complete-pair models and compare with matched C1 controls."""

import os
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from mxai.intermediate.intermediate_train import (
    OUT,
    PRIOR,
    ARCHS,
    TASKS,
    BACKBONES,
    ROOT,
    FEATURES,
    load,
    sha,
    describe,
    restore,
    Intermediate,
    start,
    score,
)
from mxai.dropout.dropout_eval import matched_auc, interval

COHORTS = ["ADNI", "OASIS3", "MIRIAD"]


@torch.no_grad()
def infer(classes, b):
    task = "_".join(classes)
    cohorts = COHORTS if task == "CN_Dementia" else COHORTS[:2]
    folder = OUT / "models" / b / task
    base = load(folder / "baseline.pt")
    sessions = base["sessions"]
    dev = pd.read_csv(ROOT / "manifest.csv")
    dev = dev[dev.fold.ge(0) & dev.Group.isin(classes)]
    assert sorted(dev.session) == sessions and set(dev.cohort) == {"ADNI"}
    source = (
        Intermediate(b, classes, "development", sessions, start(b, task, "baseline", "development"))
        .cuda()
        .eval()
    )
    data = {}
    frozen = {}
    for cohort in cohorts:
        cache = load(OUT / "features" / cohort / (task + ".pt"))
        ref = load(PRIOR / "evaluation_cache" / cohort / (task + ".pt"))
        assert cache["session"] == ref["session"] and set(dev.subject_id).isdisjoint(ref["ids"])
        maps, x = cache[b].cuda(), cache["x"].cuda()
        data[cohort] = (maps, x, ref)
        frozen[cohort] = predict_features(source, maps, x)
    for arch in ARCHS:
        path = folder / (arch + ".pt")
        obj = load(path)
        assert obj["sessions"] == sessions and obj["features"] == FEATURES and obj["arch"] == arch
        assert obj["source_sha"] == sha(PRIOR / b / task / arch / "C1.pt")
        net = restore(path).cuda().eval()
        c1 = start(b, task, arch, "development")
        source.head = net.head.__class__(len(classes), c1["config"]).cuda()
        source.head.load_state_dict(c1["head"])
        source.requires_grad_(False).eval()
        for cohort in cohorts:
            maps, x, ref = data[cohort]
            v, c = frozen[cohort]
            ctrl = source.fused(v, c).softmax(1).cpu().numpy()
            if obj["mode"] == "frozen":
                assert all(
                    torch.equal(t, source.state_dict()[k]) for k, t in net.state_dict().items()
                )
            av, ac = predict_features(net, maps, x)
            probs = net.fused(av, ac).softmax(1).cpu().numpy()
            assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1)
            if obj["mode"] == "frozen":
                np.testing.assert_allclose(probs, ctrl, atol=2e-6, rtol=0)
                # The two states are identical. Use one evaluation to avoid rounding-induced rank ties.
                probs = ctrl.copy()
            for label in [cohort, "MIRIAD_longitudinal"] if cohort == "MIRIAD" else [cohort]:
                keep = (
                    np.array(ref["baseline"]) if label == "MIRIAD" else np.ones(len(x), dtype=bool)
                )
                key = "-".join([label, task, b, arch])
                with np.load(PRIOR / "predictions" / (key + ".npz")) as z:
                    assert np.array_equal(z["session"], np.array(ref["session"])[keep])
                    drift = np.abs(ctrl[keep] - z["C1_both"]).max()
                    assert drift < 0.003, (key, drift)
                dest = OUT / "predictions" / (key + ".npz")
                np.savez_compressed(
                    dest,
                    session=np.array(ref["session"])[keep],
                    ids=np.array(ref["ids"])[keep],
                    y=ref["y"].numpy()[keep],
                    p=probs[keep],
                    c1=ctrl[keep],
                    drift=drift,
                    clinical=source.clinical.head(c).softmax(1).cpu().numpy()[keep],
                    mode=obj["mode"],
                    steps=obj["steps"],
                )
        print(b, task, arch, obj["mode"], "inference complete", flush=True)


def predict_features(net, maps, x):
    v = torch.cat(
        [net.vision.encoder.projection(describe(net.vision, net.b, z)) for z in maps.split(32)]
    )
    return v, net.clinical.encoder(x)


def stats(path):
    cohort, task, b, arch = path.stem.split("-")
    with np.load(path) as z:
        y, p, ctrl, c = z["y"], z["p"], z["c1"], z["clinical"]
        ids, g = np.unique(z["ids"], return_inverse=True)
        n = len(ids)
        w = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=2000)
        weights = np.vstack([np.ones(len(y)), w[:, g]])
        draws = matched_auc(y, p, weights)
        a, l, h = interval(draws)
        metrics = score(torch.tensor(y), p)
        assert abs(a - metrics["auroc"]) < 1e-10
        err = p.max(1) - (p.argmax(1) == y)
        bins = np.minimum((10 * p.max(1)).astype(int), 9)
        row = dict(
            cohort=cohort,
            task=task,
            backbone=b,
            arch=arch,
            mode=z["mode"].item(),
            steps=z["steps"].item(),
            subjects=n,
            visits=len(y),
            **metrics,
            low=l,
            high=h,
            valid=np.isfinite(draws[1:]).sum(),
            brier=np.mean(((p - np.eye(p.shape[1])[y]) ** 2).sum(1)),
            ece=abs(np.bincount(bins, weights=err)).sum() / len(y),
            nll=log_loss(y, p.astype(float) / p.astype(float).sum(1, keepdims=True)),
            max_drift=z["drift"].item(),
        )
        prev = (
            ROOT.parent
            / "fusion_study"
            / "dense_late"
            / cohort.replace("_longitudinal", "/longitudinal")
            / (task + ".csv")
        )
        tab = pd.read_csv(prev).set_index("session").loc[z["session"]]
        classes = task.split("_")
        assert np.array_equal(tab.subject_id, z["ids"]) and np.array_equal(
            pd.Index(classes).get_indexer(tab.Group), y
        )
        late = tab[
            [("dense_" if b == "dense" else "") + "clinical_stack__" + k for k in classes]
        ].values
        for name, probs in [("c1", ctrl), ("clinical", c), ("stack", late)]:
            ref = matched_auc(y, probs, weights)
            row[name] = ref[0]
            row[name + "_delta"], row[name + "_lo"], row[name + "_hi"] = interval(draws - ref)
        return row


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    assert (OUT / "features.ok").exists()
    files = json.loads((OUT / "lock.json").read_text())
    assert len(files) == 49
    for path, digest in files.items():
        assert sha(Path(path)) == digest
    folder = OUT / "predictions"
    folder.mkdir(exist_ok=True)
    for classes in TASKS:
        for b in BACKBONES:
            infer(classes, b)
    paths = sorted(folder.glob("*.npz"))
    assert len(paths) == 120
    print("Scoring 120 paired comparisons", flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(stats, paths))
    df = pd.DataFrame(rows)
    assert df.valid.min() > 1900 and df.auroc.notna().all()
    df.to_csv(OUT / "results.csv", index=False)
    print("Complete", len(df), "paired results", flush=True)


if __name__ == "__main__":
    main()
