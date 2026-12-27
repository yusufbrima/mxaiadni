"""ADNI development model selection. Fold scores used for tuning are not test estimates."""

import json
import os
import sys
import numpy as np
import pandas as pd
import optuna
import torch
from torch import nn
from torch.nn import functional as F
from mxai.fusion.fusion_late import OUT, BASE, ROOT, TASKS as TASKS
from mxai.training.train_clinical import score

KINDS = ["concat", "gate", "attention", "residual", "bilinear"]
DROPS = [
    (0.0, 0.0),
    (0.05, 0.05),
    (0.125, 0.125),
    (0.25, 0.25),
    (0.2, 0.05),
    (0.05, 0.2),
    (0.4, 0.1),
    (0.1, 0.4),
]


class Joint(nn.Module):
    def __init__(self, n, cfg):
        super().__init__()
        self.kind = cfg["kind"]
        w = cfg["width"]
        self.v = nn.Linear(128, w)
        self.c = nn.Linear(64, w)
        if self.kind == "gate":
            self.gate = nn.Linear(2 * w, w)
        if self.kind == "attention":
            self.attn = nn.MultiheadAttention(w, cfg["heads"], batch_first=True)
        layers = []
        dim = w * (3 if self.kind == "bilinear" else 2) + 2
        for _ in range(cfg["depth"]):
            layers.extend(
                [nn.Linear(dim, w), getattr(nn, cfg["activation"])(), nn.Dropout(cfg["drop"])]
            )
            dim = w
        self.head = nn.Sequential(*layers, nn.Linear(dim, n))

    def forward(self, v, c, vc, cc, missing=(0.0, 0.0), condition="both"):
        mask = v.new_ones(len(v), 2)
        if condition == "vision":
            mask[:, 1] = 0
        elif condition == "clinical":
            mask[:, 0] = 0
        elif condition != "both":
            raise ValueError(condition)
        elif self.training:
            a, b = missing
            assert min(a, b) >= 0 and a + b <= 1
            u = torch.rand(len(v), device=v.device)
            mask[u < a, 0] = 0
            mask[u >= 1 - b, 1] = 0

        def project(layer, x, i):
            return layer(F.layer_norm(x, (x.shape[1],))).masked_fill(mask[:, i : i + 1] == 0, 0)

        x, y = project(self.v, v, 0), project(self.c, c, 1)
        parts = [x, y]
        if self.kind == "gate":
            g = self.gate(torch.cat(parts, 1)).sigmoid()
            parts = [x * g, y * (1 - g)]
        elif self.kind == "attention":
            z = torch.stack(parts, 1)
            a = self.attn(z, z, z, key_padding_mask=mask == 0, need_weights=False)[0]
            parts = list(((z + a) * mask.unsqueeze(-1)).unbind(1))
        elif self.kind == "bilinear":
            parts.append(x * y)
        logits = self.head(torch.cat([*parts, mask], 1))
        if self.kind == "residual":
            logits = logits + torch.where(mask[:, 1:] > 0, cc, vc)
        return logits


def data(task, scope):
    root = BASE / task
    z = torch.load(root / f"{scope}_embeddings.pt", weights_only=True)
    state = torch.load(root / f"{scope}.pt", weights_only=True, map_location="cpu")
    d = pd.read_csv(ROOT / "manifest.csv").set_index("session").loc[z["session"]]
    n = z["train_size"]
    assert (
        set(d.cohort) == {"ADNI"} and d.fold.min() >= 0 and sorted(d.index[:n]) == state["sessions"]
    )
    assert set(d.subject_id[:n]).isdisjoint(d.subject_id[n:])
    assert np.array_equal(pd.Index(state["classes"]).get_indexer(d.Group), z["y"].numpy())
    weights = torch.tensor(
        1 / d.iloc[:n].groupby("subject_id").Group.transform("size").values, dtype=torch.float32
    )
    v, c = z["vision"], z["clinical"]

    def head(key, x):
        s = state["state"]
        return F.linear(x, s[key + ".head.weight"], s[key + ".head.bias"])

    return (v, c, head("vision", v), head("clinical", c)), z["y"], weights / weights.mean(), n


def train(batch, cfg, missing=(0.0, 0.0), model_factory=Joint):
    xs, y, w, n = batch
    torch.manual_seed(42)
    net = model_factory(xs[2].shape[1], cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    weights = n / y[:n].bincount().float() / xs[2].shape[1] if cfg["loss"] == "weighted" else None
    for _ in range(cfg["steps"]):
        ix = torch.randint(n, (cfg["batch"],))
        p = net(*(x[ix] for x in xs), missing=missing)
        loss = F.cross_entropy(
            p, y[ix], reduction="none", weight=weights, label_smoothing=cfg["smooth"]
        )
        if cfg["loss"] == "focal":
            loss = loss * (1 - (-loss).exp()) ** 2
        if cfg["participant"]:
            loss = loss * w[ix]
        opt.zero_grad()
        loss.mean().backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(net, batch, condition="both"):
    xs, y, _, n = batch
    p = net(*(x[n:] for x in xs), condition=condition).softmax(1).numpy()
    return score(y[n:], p)


def main(task, stage, *, trials=30, output=OUT):
    torch.set_num_threads(1)
    os.umask(0o077)
    folder = output / task
    folder.mkdir(exist_ok=True)
    folds = [data(task, f"fold_{i}") for i in range(5)]
    if stage == "search":
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        for kind in (KINDS * 3)[:trials]:
            study.enqueue_trial({"kind": kind})

        def objective(t):
            choose = t.suggest_categorical
            cfg = dict(
                kind=choose("kind", KINDS),
                width=choose("width", [32, 64, 128, 256]),
                heads=choose("heads", [2, 4, 8]),
                depth=t.suggest_int("depth", 1, 3),
                activation=choose("activation", ["GELU", "ReLU", "SiLU"]),
                drop=t.suggest_float("drop", 0.1, 0.6),
                lr=t.suggest_float("lr", 1e-5, 0.01, log=True),
                wd=t.suggest_float("wd", 1e-6, 0.1, log=True),
                steps=choose("steps", [40, 80, 120]),
                loss=choose("loss", ["ce", "weighted", "focal"]),
                smooth=choose("smooth", [0.0, 0.05, 0.15]),
                batch=choose("batch", [16, 32, 64, 128]),
                participant=choose("participant", [True, False]),
            )
            scores = [evaluate(train(b, cfg), b) for b in folds]
            t.set_user_attr("folds", scores)
            print(task, t.number, cfg["kind"], np.mean([s["auroc"] for s in scores]), flush=True)
            return np.mean([s["auroc"] for s in scores])

        study.optimize(objective, n_trials=trials)
        study.trials_dataframe().to_csv(folder / "search.csv", index=False)
        (folder / "recipe.json").write_text(json.dumps(study.best_params, indent=2))
    else:
        cfg = json.loads((folder / "recipe.json").read_text())
        rows = []
        for i, missing in enumerate(DROPS):
            for f, b in enumerate(folds):
                net = train(b, cfg, missing)
                for condition in ("both", "vision", "clinical"):
                    rows.append(
                        dict(
                            drop_id=i,
                            drop_mri=missing[0],
                            drop_clinical=missing[1],
                            fold=f,
                            condition=condition,
                            **evaluate(net, b, condition),
                        )
                    )
        df = pd.DataFrame(rows)
        df.to_csv(folder / "dropout.csv", index=False)
        means = df.groupby(["drop_id", "condition"]).auroc.mean().unstack()
        # Prespecified robustness weighting favors complete pairs.
        winner = int((0.6 * means.both + 0.2 * means.clinical + 0.2 * means.vision).idxmax())
        (folder / "drop.json").write_text(json.dumps(DROPS[winner]))
        print(task, winner, means, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
