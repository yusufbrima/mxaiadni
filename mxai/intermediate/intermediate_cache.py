"""Restore session-matched fold starts and cache the frozen DenseNet trunk."""

import os
import json
import hashlib
import torch
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from mxai.dropout.dropout_train import (
    BASE,
    ARCHS,
    BACKBONES,
    TASKS,
    TASK_NAMES,
    OUT as PRIOR,
    batch,
    fit,
    evaluate,
)
from mxai.dropout.dropout_cache import MRI, read_index, images, load_vision

OUT = PRIOR.parent / "intermediate"
SCOPES = [f"fold_{i}" for i in range(5)] + ["development"]


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def save(obj, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def recover(job):
    b, t, scope = job
    f = int(scope[-1])
    data = batch(b, t, scope)
    for a in ARCHS:
        src = PRIOR / b / t / a
        path = OUT / "starts" / b / t / scope / (a + ".pt")
        if path.exists():
            continue
        cfg = load(src / "C1.pt")["config"]
        ref = pd.read_csv(src / "folds.csv")
        ref = ref[(ref.schedule == "C1") & (ref.fold == f) & (ref.condition == "both")].iloc[0]
        model = fit(data, cfg, (0.0, 0.0))
        metrics = evaluate(model, data, True)[0]
        for k in ["accuracy", "macro_f1", "balanced_accuracy", "auroc"]:
            assert np.isclose(metrics[k], ref[k], rtol=0, atol=1e-10), (
                job,
                a,
                k,
                metrics[k],
                ref[k],
            )
        save(dict(head=model.state_dict(), config=cfg, task=t, backbone=b, scope=scope), path)
    print("verified", job, flush=True)


def starts():
    files = json.loads((PRIOR / "lock.json").read_text())
    for b in BACKBONES:
        for t in TASK_NAMES:
            for a in ARCHS:
                path = PRIOR / b / t / a / "C1.pt"
                assert sha(path) == files[str(path)]
    print("48 full development C1 checksums verified", flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(
            pool.map(
                recover, [(b, t, s) for b in BACKBONES for t in TASK_NAMES for s in SCOPES[:-1]]
            )
        )
    (OUT / "starts.ok").write_text("240 verified folds\n")


@torch.no_grad()
def dense_cache():
    d = read_index(MRI).reset_index(names="pos").set_index("session")
    for classes in TASKS:
        t = "_".join(classes)
        for scope in SCOPES:
            path = OUT / "trunk" / t / f"{scope}.pt"
            if path.exists():
                continue
            z = load(BASE / t / f"{scope}_embeddings.pt")
            rows = d.loc[z["session"]]
            model = (
                load_vision(
                    "dense_tuned", classes, scope, training_sessions=rows.index[: z["train_size"]]
                )
                .to(device="cuda", memory_format=torch.channels_last_3d)
                .eval()
            )
            enc = model.encoder
            size = enc.resolution
            x = images(size)
            trunk = enc.backbone[:-2]
            assert list(trunk._modules)[-1] == "transition3"
            outputs = []
            for ix in torch.tensor(rows.pos.values).split({64: 16, 96: 8, 128: 4}[size]):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs.append(
                        trunk(
                            x[ix]
                            .cuda()
                            .half()
                            .float()
                            .contiguous(memory_format=torch.channels_last_3d)
                        ).cpu()
                    )
            maps = torch.cat(outputs)
            assert torch.isfinite(maps.float()).all()
            save(dict(maps=maps, session=z["session"]), path)
            print(t, scope, list(maps.shape), flush=True)


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "starts":
        starts()
    else:
        dense_cache()
