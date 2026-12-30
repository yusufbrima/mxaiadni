"""Fixed development recipes. No external or test scores used for fitting."""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch

from mxai.dropout.dropout_train import ARCHS, BACKBONES, BASE, OUT, DropHead, batch, fit
from mxai.evaluation.five_cache import CLASSES, DEST, FIVE, ROOT, TASK, N
from mxai.intermediate.intermediate_train import load
from mxai.models.clinical_encoder import FEATURES, ClinicalClassifier, load_clinical
from mxai.training.train_clinical import RECIPES
from mxai.training.train_clinical import fit as fit_clinical


def xdata(df, cols):
    return torch.tensor(df[cols].to_numpy("float32"))


def train():
    d = pd.read_csv(ROOT / "manifest.csv")
    z = load(BASE / TASK / "development_embeddings.pt")
    dev = d.set_index("session").loc[z["session"]].reset_index()
    assert len(dev) == 1835 and dev.subject_id.nunique() == 567 and set(dev.cohort) == {"ADNI"}
    assert dev.fold.min() >= 0 and set(dev.subject_id).isdisjoint(d[d.fold.lt(0)].subject_id)
    spec = load(OUT.parent / "clinical_neural" / TASK / "development.pt")
    recipe = RECIPES.index(spec["params"])
    old = load_clinical(CLASSES, "development", training_sessions=dev.session)
    _, y, w, n = batch("sfcn", TASK, "development")
    assert n == len(dev) and np.array_equal(pd.Index(CLASSES).get_indexer(dev.Group), y)
    # Reuse the clinical recipe, seed and original training row order.
    train_order = d[d.fold.ge(0)].reset_index(drop=True)
    a = xdata(train_order, FIVE)
    target = torch.tensor(pd.Index(CLASSES).get_indexer(train_order.Group), dtype=torch.long)
    wt = torch.tensor(
        1 / train_order.groupby("subject_id").session.transform("size").values, dtype=torch.float32
    )
    net, _ = fit_clinical((a, target, wt / wt.mean()), 3, recipe, spec["steps"])
    assert net.encoder.median.numel() == 5
    with torch.no_grad():
        c = net.encoder(xdata(dev, FIVE))
        logits = net.head(c)
        orig = old.encoder(xdata(dev, FEATURES))
    info = dict(
        features=FIVE,
        classes=list(CLASSES),
        config=spec["params"],
        steps=spec["steps"],
        sessions=spec["training_digest"],
        seed=42,
    )
    torch.save(dict(state=net.state_dict(), **info), DEST / "clinical.pt")
    for b in BACKBONES:
        (v, c0, vl, cl), yb, wb, nb = batch(b, TASK, "development")
        torch.testing.assert_close(c0, orig, atol=0.0001, rtol=0.0001)
        assert torch.equal(yb, y) and torch.equal(w, wb) and nb == n
        for k in ARCHS:
            baseline = load(OUT / b / TASK / k / "C1.pt")
            cfg = baseline["config"]
            assert cfg["kind"] == k and not any(baseline["drop"])
            head = fit(((v, c, vl, logits), y, w, n), cfg, (0.0, 0.0))
            torch.save(dict(head=head.state_dict(), config=cfg), DEST / (b + "_" + k + ".pt"))
    info["hashes"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in DEST.glob("*.pt")
        if f.name != "nacc.pt"
    }
    assert len(info["hashes"]) == 13
    (DEST / "lock.json").write_text(json.dumps(info, indent=2))
    print("ADNI training complete", n, net.encoder.median)


@torch.no_grad()
def predict(co):
    md = json.loads((DEST / "lock.json").read_text())
    assert all(
        hashlib.sha256((DEST / k).read_bytes()).hexdigest() == h for k, h in md["hashes"].items()
    )
    d = pd.read_csv(ROOT / "manifest.csv")
    idx = pd.read_csv(N / "transfer" / f"{co}_index.csv")
    if co == "NACC":
        q = pd.read_csv(N / "multimodal_cohort.csv")
        z = load(DEST / "nacc.pt")
        vs = {b: (z[b], z[b + "_logits"]) for b in BACKBONES}
    else:
        q = d.query("fold<0")
        z = load(OUT / "evaluation_cache" / ("ADNI" if co == "ADNI5" else co) / (TASK + ".pt"))
        v, _, vl, _, dv, dl = z["xs"]
        vs = {"sfcn": (v, vl), "dense": (dv, dl)}
    q = q.set_index("session").loc[idx.session].reset_index()
    assert q[idx.columns].equals(idx) and q.session.is_unique and q[FIVE].notna().all().all()
    assert len(q) == dict(ADNI5=195, OASIS3=793, NACC=5192)[co]
    order = pd.Index(z["session"]).get_indexer(idx.session)
    assert min(order) >= 0
    old = load_clinical(CLASSES, "development", training_sessions=d[d.fold >= 0].session)
    net = ClinicalClassifier(md["config"], 3, n_features=5)
    net.load_state_dict(load(DEST / "clinical.pt")["state"])
    net.eval()
    pred = {}
    original = q[FEATURES].copy()
    original[["MMSE", "DIGITSCOR"]] = np.nan
    ref = np.load(N / "transfer" / f"{co}_predictions.npz")
    for condition, model, x in [
        ("masked", old, xdata(original, FEATURES)),
        ("refit", net, xdata(q, FIVE)),
    ]:
        c = model.encoder(x)
        cl = model.head(c)
        pred["clinical_" + condition] = cl.softmax(1).numpy()
        for b, (v, vl) in vs.items():
            p = vl[order].softmax(1).numpy()
            if condition == "refit":
                print(co, b, "max MRI probability deviation", abs(p - ref[b + "_mri"]).max())
                np.testing.assert_allclose(p, ref[b + "_mri"], atol=0.003, rtol=0)
                pred[b + "_mri"] = ref[b + "_mri"]
            for k in ARCHS:
                key = b + "_" + k
                path = (
                    OUT / b / TASK / k / "C1.pt" if condition == "masked" else DEST / (key + ".pt")
                )
                record = load(path)
                head = DropHead(3, record["config"])
                head.load_state_dict(record["head"])
                pred[key + "_" + condition] = (
                    head.eval()(v[order], c, vl[order], cl).softmax(1).numpy()
                )
                if condition == "refit":
                    pred[key + "_original"] = ref[key + "_five"]
    np.savez_compressed(DEST / (co + ".npz"), **pred, session=idx.session.to_numpy(str))
    print("Verified", co, len(idx))


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    os.umask(0o077)
    for arg in sys.argv[1:]:
        if arg == "train":
            train()
        else:
            predict(arg)
