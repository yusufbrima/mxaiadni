"""Select adaptation on ADNI development folds, then lock the final models."""

import os
import hashlib
import numpy as np
import pandas as pd
import json
import torch
from torch.nn import functional as F
from mxai.fusion.fusion_search import train, data, OUT, ROOT, TASKS, BASE, score
from mxai.models.clinical_encoder import FEATURES
from mxai.fusion.paired_fusion import load_paired
from mxai.models.sfcn_ukb import descriptors, OUT as MRI
from mxai.training.train_medicalnet import read_index

MODES = ["frozen", "projection", "clinical", "tail_clinical", "progressive"]
CONDITIONS = ["both", "clinical", "vision"]


def features(model, maps, x):
    enc = model.vision.encoder
    with torch.autocast("cuda", dtype=torch.float16):
        h = enc.backbone.feature_extractor[4](maps.contiguous(memory_format=torch.channels_last_3d))
        z = enc.backbone.feature_extractor[5](h)
    v = enc.projection(descriptors(h.float(), z.float())[enc.projection.mode])
    c = model.clinical.encoder(x)
    return v, c, model.vision.head(v), model.clinical.head(c)


def adapt(model, net, mode, x, y, w, indices, maps, missing):
    if mode == "frozen":
        return
    torch.manual_seed(42)
    groups = [dict(params=net.parameters(), lr=1e-4)]
    enc = model.vision.encoder

    def add(layer, lr):
        layer.requires_grad_(True)
        groups.append(dict(params=layer.parameters(), lr=lr))

    if mode != "clinical":
        add(enc.projection, 5e-5)
    if mode != "projection":
        add(model.clinical.encoder, 3e-5)
    tail = enc.backbone.feature_extractor[4:]
    if mode in ["tail_clinical", "progressive"]:
        add(tail, 1e-5)
        if mode == "progressive":
            tail.requires_grad_(False)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    net.train()
    for step in range(24):
        if mode == "progressive" and step == 12:
            tail.requires_grad_(True)
        ix = torch.randint(len(w), (32,), device="cuda")
        args = features(model, maps[indices[ix]], x[ix])
        loss = F.cross_entropy(net(*args, missing=missing), y[ix], reduction="none")
        opt.zero_grad()
        scaler.scale((loss * w[ix]).mean()).backward()
        scaler.step(opt)
        scaler.update()
    net.eval()


@torch.no_grad()
def report(net, xs, y):
    result = []
    for key in CONDITIONS:
        p = net(*xs, condition=key).softmax(1).cpu().numpy()
        assert np.isfinite(p).all()
        if key != "both":
            masked = list(xs)
            for j in [0, 2] if key == "clinical" else [1, 3]:
                masked[j] = torch.full_like(xs[j], float("nan"))
            torch.testing.assert_close(net(*masked, condition=key), net(*xs, condition=key))
        result.append(dict(condition=key, **score(y, p)))
    return result


def experiment(classes, scope, mode, d, maps, save=False):
    task = "_".join(classes)
    folder = OUT / task
    cfg = json.loads((folder / "recipe.json").read_text())
    missing = json.loads((folder / "drop.json").read_text())
    batch = data(task, scope)
    _, y, w, n = batch
    sessions = torch.load(BASE / task / f"{scope}_embeddings.pt", weights_only=True)["session"]
    frame = d.loc[sessions]
    x = torch.tensor(frame[FEATURES].values, dtype=torch.float32, device="cuda")
    ix = torch.tensor(frame["position"].values, device="cuda")
    net = train(batch, cfg, missing).cuda()
    model = load_paired(classes, scope).cuda().eval()
    adapt(model, net, mode, x, y.cuda(), w.cuda(), ix, maps, missing)
    if save:
        state = dict(
            task=task,
            classes=classes,
            features=FEATURES,
            mode=mode,
            recipe=cfg,
            drop=missing,
            sessions=sorted(sessions),
            branches=model.cpu().state_dict(),
            joint=net.cpu().state_dict(),
        )
        assert all(
            torch.isfinite(t).all() for k in ("branches", "joint") for t in state[k].values()
        )
        torch.save(state, folder / "locked.pt")
        return
    with torch.no_grad():
        chunks = [
            features(model, maps[ix[j : j + 32]], x[j : j + 32]) for j in range(n, len(x), 32)
        ]
        xs = [torch.cat(col) for col in zip(*chunks)]
        return report(net, xs, y[n:])


def main():
    torch.set_num_threads(1)
    os.umask(0o077)
    idx = read_index(MRI)
    d = pd.read_csv(ROOT / "manifest.csv").set_index("session").loc[idx.session]
    d["position"] = np.arange(len(d))
    maps = torch.from_numpy(np.load(MRI / "stem.npy")).cuda()
    winners = {}
    for classes in TASKS:
        task = "_".join(classes)
        path = OUT / task / "adapt.csv"
        rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        for mode in MODES:
            for f in range(5):
                if sum(r["mode"] == mode and r["fold"] == f for r in rows) == 3:
                    continue
                metrics = experiment(classes, f"fold_{f}", mode, d, maps)
                rows.extend(dict(mode=mode, fold=f, **m) for m in metrics)
                pd.DataFrame(rows).to_csv(path, index=False)
                print(task, mode, f, metrics[0]["auroc"], flush=True)
        table = pd.DataFrame(rows).groupby(["mode", "condition"]).auroc.mean().unstack()
        winners[task] = (0.6 * table.both + 0.2 * table.clinical + 0.2 * table.vision).idxmax()
        print(task, table, winners[task], flush=True)
    for classes in TASKS:
        experiment(classes, "development", winners["_".join(classes)], d, maps, save=True)
    files = [
        *OUT.glob("*.joblib"),
        *OUT.glob("*/locked.pt"),
        ROOT.parent / "tabular_hpo" / "selected.json",
    ]
    assert len(files) == 17
    (OUT / "lock.json").write_text(
        json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, indent=2)
    )


if __name__ == "__main__":
    main()
