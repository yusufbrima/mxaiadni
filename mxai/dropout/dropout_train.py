"""Controlled, matched training for eight whole-modality dropout schedules."""

import os
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from mxai.fusion.fusion_search import DROPS, BASE, TASKS, data, score, Joint
from mxai.fusion.fusion_cross_attention import CrossAttention
from mxai.dropout.dropout_cache import OUT

ARCHS = ["baseline", "concat", "gate", "attention", "residual", "bilinear"]
BACKBONES = ["sfcn", "dense"]
CONDITIONS = ["both", "clinical", "vision"]
TASK_NAMES = ["_".join(c) for c in TASKS]
BASELINE = dict(
    width=64,
    batch=64,
    lr=0.001,
    wd=0.01,
    steps=100,
    drop=0.3,
    participant=True,
    smooth=0.0,
    loss="ce",
    activation="GELU",
    depth=1,
    heads=4,
)


def candidates(kind):
    if kind == "baseline":
        return [dict(BASELINE, kind=kind)]
    rng = np.random.default_rng(42)
    grid = [dict(BASELINE, kind=kind)]

    def pick(values):
        return values[rng.integers(len(values))]

    for _ in range(29):
        grid.append(
            dict(
                kind=kind,
                width=pick([32, 64, 128, 256]),
                depth=pick([1, 2, 3]),
                batch=pick([16, 32, 64, 128]),
                steps=pick([40, 80, 120]),
                heads=pick([2, 4, 8]),
                activation=pick(["GELU", "SiLU", "ReLU"]),
                participant=pick([True, False]),
                smooth=pick([0.0, 0.05, 0.15]),
                loss=pick(["ce", "weighted", "focal"]),
                lr=10 ** rng.uniform(-5, -2),
                wd=10 ** rng.uniform(-6, -1),
                drop=rng.uniform(0.1, 0.6),
            )
        )
    return grid


class DropHead(nn.Module):
    def __init__(self, n, cfg):
        super().__init__()
        self.kind = cfg["kind"]
        if self.kind == "baseline":
            self.net = nn.Sequential(
                nn.Linear(194, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, n)
            )
        else:
            self.net = (CrossAttention if self.kind == "attention" else Joint)(n, cfg)
        self.rng = torch.Generator().manual_seed(2026)
        self.counts = torch.zeros(2, dtype=torch.long)

    def forward(self, v, c, vc, cc, missing=(0.0, 0.0), condition="both"):
        # Separate mask RNG keeps initialization, batch order and unit dropout paired.
        mask = v.new_ones((len(v), 2))
        if condition == "clinical":
            mask[:, 0] = 0
        elif condition == "vision":
            mask[:, 1] = 0
        elif condition != "both":
            raise ValueError(condition)
        elif self.training and any(missing):
            a, b = missing
            assert min(a, b) >= 0 and a + b <= 1
            u = torch.rand(len(v), generator=self.rng).to(v.device)
            mask[:, 0] = u >= a
            mask[:, 1] = u < 1 - b
            self.counts += (mask == 0).sum(0).cpu()
        mx, my = mask.split(1, 1)
        v = F.layer_norm(v.masked_fill(mx == 0, 0), (128,))
        c = F.layer_norm(c.masked_fill(my == 0, 0), (64,))
        net = self.net
        if self.kind == "baseline":
            return net(torch.cat([v, c, mask], 1))
        x, y = net.v(v) * mx, net.c(c) * my
        parts = [x, y]
        if self.kind == "gate":
            gate = net.gate(torch.cat(parts, 1)).sigmoid()
            parts = [x * gate, y * (1 - gate)]
        elif self.kind == "attention":
            x = x.reshape(len(x), 4, -1)
            y = y.reshape(len(y), 4, -1)
            # Skip both cross-modal corrections if either stream is unavailable.
            valid = (mx * my).unsqueeze(-1)
            a = net.read_clinical(x, y, y, need_weights=False)[0]
            b = net.read_mri(y, x, x, need_weights=False)[0]
            parts = [(x + valid * a).flatten(1), (y + valid * b).flatten(1)]
        elif self.kind == "bilinear":
            parts.append(x * y)
        logits = net.head(torch.cat([*parts, mask], 1))
        if self.kind == "residual":
            logits = logits + torch.where(my.bool(), cc, vc)
        return logits


@lru_cache(maxsize=12)
def batch(backbone, task, scope):
    xs, y, w, n = data(task, scope)
    if backbone == "dense":
        cache = torch.load(OUT / "cache" / task / f"{scope}.pt", weights_only=True)
        source = torch.load(BASE / task / f"{scope}_embeddings.pt", weights_only=True)
        assert cache["session"] == source["session"]
        xs = (cache["vision"], xs[1], cache["logits"], xs[3])
    return xs, y, w, n


def fit(b, cfg, drop):
    xs, y, w, n = b
    torch.manual_seed(42)
    net = DropHead(xs[2].size(1), cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    wt = n / y[:n].bincount().float() / xs[2].size(1) if cfg["loss"] == "weighted" else None
    net.train()
    for _ in range(cfg["steps"]):
        ix = torch.randint(n, (cfg["batch"],))
        logits = net(*(x[ix] for x in xs), missing=drop)
        loss = F.cross_entropy(
            logits, y[ix], weight=wt, reduction="none", label_smoothing=cfg["smooth"]
        )
        if cfg["loss"] == "focal":
            loss = loss * (1 - (-loss).exp()) ** 2
        opt.zero_grad(set_to_none=True)
        (loss * w[ix] if cfg["participant"] else loss).mean().backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert all(bool(k) == bool(p) for k, p in zip(net.counts, drop))
    return net.eval()


@torch.no_grad()
def evaluate(net, b, full):
    xs, y, _, n = b
    args = [x[n:] for x in xs]
    if not full:
        p = net(*args).softmax(1).numpy()
        return roc_auc_score(
            y[n:].numpy(), p[:, 1] if p.shape[1] == 2 else p, multi_class="ovr", average="macro"
        )
    rows = []
    for key in CONDITIONS:
        logits = net(*args, condition=key)
        if key != "both":
            masked = list(args)
            for j in [0, 2] if key == "clinical" else [1, 3]:
                masked[j] = torch.full_like(args[j], float("nan"))
            torch.testing.assert_close(logits, net(*masked, condition=key))
        rows.append(dict(condition=key, **score(y[n:], logits.softmax(1).numpy())))
    return rows


def run(spec):
    backbone, task, kind = spec
    folder = OUT / backbone / task / kind
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "done").exists():
        return
    folds = [batch(backbone, task, f"fold_{f}") for f in range(5)]
    grid = candidates(kind)
    history = []
    for trial, cfg in enumerate(grid):
        path = folder / f"trial_{trial}.json"
        if not path.exists():
            auc = [evaluate(fit(b, cfg, DROPS[0]), b, False) for b in folds]
            path.write_text(json.dumps(dict(config=cfg, aucs=auc, mean=np.mean(auc))))
        record = json.loads(path.read_text())
        assert record["config"] == cfg
        history.append(record["mean"])
    idx = int(np.argmax(history))
    cfg = grid[idx]
    best = json.loads((folder / f"trial_{idx}.json").read_text())
    rows = []
    full = batch(backbone, task, "development")
    for i, drop in enumerate(DROPS):
        for f, b in enumerate(folds):
            net = fit(b, cfg, drop)
            scores = evaluate(net, b, True)
            if i == 0:
                assert np.isclose(scores[0]["auroc"], best["aucs"][f])
            for row in scores:
                rows.append(
                    dict(
                        backbone=backbone,
                        task=task,
                        arch=kind,
                        trial=idx,
                        schedule=f"C{i + 1}",
                        fold=f,
                        p_mri=drop[0],
                        p_clinical=drop[1],
                        draws=cfg["batch"] * cfg["steps"],
                        masked_mri=int(net.counts[0]),
                        masked_clinical=int(net.counts[1]),
                        **row,
                    )
                )
        net = fit(full, cfg, drop)
        torch.save(
            dict(
                config=cfg,
                drop=drop,
                counts=net.counts,
                head=net.state_dict(),
                task=task,
                backbone=backbone,
            ),
            folder / f"C{i + 1}.pt",
        )
    pd.DataFrame(rows).to_csv(folder / "folds.csv", index=False)
    (folder / "done").write_text(str(idx))
    print("DONE", spec, idx, round(history[idx], 4), flush=True)


def main():
    import time

    os.umask(0o077)
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = []
        for backbone, task in product(BACKBONES, TASK_NAMES):
            while backbone == "dense" and not (OUT / "cache" / task / "development.pt").exists():
                for job in jobs:
                    if job.done():
                        job.result()
                time.sleep(3)
            for kind in ["attention", "bilinear", "gate", "concat", "residual", "baseline"]:
                jobs.append(pool.submit(run, (backbone, task, kind)))
        for job in jobs:
            job.result()
    folds = pd.concat(pd.read_csv(p) for p in OUT.glob("*/*/*/folds.csv"))
    assert len(folds) == 5760
    folds.to_csv(OUT / "folds.csv", index=False)
    g = ["backbone", "task", "arch", "schedule"]
    means = folds.groupby(g + ["condition"]).auroc.mean().unstack()
    means["utility"] = 0.6 * means.both + 0.2 * means.clinical + 0.2 * means.vision
    means.to_csv(OUT / "means.csv")
    winners = (
        means.reset_index()
        .sort_values(["utility", "schedule"], ascending=[False, True])
        .drop_duplicates(g[:3])
    )
    winners.to_csv(OUT / "chosen.csv", index=False)
    files = list(OUT.glob("*/*/*/C*.pt"))
    assert len(files) == 384
    (OUT / "lock.json").write_text(
        json.dumps(
            {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files + [OUT / "chosen.csv"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
