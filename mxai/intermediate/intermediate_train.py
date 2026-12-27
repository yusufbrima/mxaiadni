"""C1-only, independent warm starts. Selection is on ADNI development folds."""

import os
import json
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import pandas as pd
from mxai.intermediate.intermediate_cache import (
    OUT,
    PRIOR,
    MRI,
    BASE,
    BACKBONES,
    ARCHS,
    TASKS,
    SCOPES,
    load,
    save,
    sha,
    read_index,
    load_vision,
)
from mxai.dropout.dropout_train import DropHead, score
from mxai.models.clinical_encoder import load_clinical, ROOT, FEATURES
from mxai.models.sfcn_ukb import descriptors

RATES = dict(head=1e-4, projection=5e-5, clinical=3e-5, tail=1e-5)
MODES = ["frozen", "projection", "clinical", "joint", "progressive"]
HORIZONS = [16, 24]


def tail_of(model, b):
    enc = model.encoder
    return enc.backbone.feature_extractor[4:] if b == "sfcn" else enc.backbone[-2:]


def trunk_of(model, b, x):
    enc = model.encoder
    if b == "sfcn":
        from mxai.models.sfcn_ukb import prepare

        with torch.autocast("cuda", dtype=torch.float16):
            return enc.backbone.feature_extractor[:4](
                prepare(x).contiguous(memory_format=torch.channels_last_3d)
            )
    if enc.resolution == 64:
        x = F.avg_pool3d(x.float(), 2)
    elif enc.resolution == 96:
        x = F.interpolate(x.float(), size=96, mode="trilinear", align_corners=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return enc.backbone[:-2](x.half().float().contiguous(memory_format=torch.channels_last_3d))


def describe(model, b, x, fp32=False):
    enc = model.encoder
    x = x.contiguous(memory_format=torch.channels_last_3d)
    if b == "sfcn":
        seq = enc.backbone.feature_extractor
        with torch.autocast("cuda", dtype=torch.float16, enabled=not fp32):
            h = seq[4](x.float() if fp32 else x)
            z = seq[5](h)
        return descriptors(h.float(), z.float())[enc.projection.mode]
    seq = enc.backbone
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = seq.norm5(seq.denseblock4(x))
        fin = F.relu(z).mean((2, 3, 4))
        if enc.multiscale:
            fin = torch.cat([x.mean((2, 3, 4)), fin], 1)
        return fin.float()


class Intermediate(nn.Module):
    def __init__(self, b, classes, scope, sessions, state):
        super().__init__()
        self.b = b
        self.vision = load_vision(b + "_tuned", classes, scope, training_sessions=sessions)
        self.clinical = load_clinical(classes, scope, training_sessions=sessions)
        self.head = DropHead(len(classes), state["config"])
        self.head.load_state_dict(state["head"])
        self.requires_grad_(False).eval()

    def fused(self, v, c):
        return self.head(v, c, self.vision.head(v), self.clinical.head(c))

    def forward(self, image, tabular):
        return self.fused(self.vision.encoder(image), self.clinical.encoder(tabular))

    def parts(self):
        return dict(
            head=self.head,
            projection=self.vision.encoder.projection,
            clinical=self.clinical.encoder,
            tail=tail_of(self.vision, self.b),
        )


def restore(path):
    obj = load(path)
    net = Intermediate(obj["backbone"], tuple(obj["classes"]), "development", obj["sessions"], obj)
    net.load_state_dict(obj["state"])
    return net.eval()


def start(b, t, a, scope):
    if scope == "development":
        return load(PRIOR / b / t / a / "C1.pt")
    return load(OUT / "starts" / b / t / scope / (a + ".pt"))


class Study:
    def __init__(self, b, classes, scope, manifest, stem):
        t = "_".join(classes)
        self.b, self.t, self.scope, self.classes = b, t, scope, classes
        z = load(BASE / t / f"{scope}_embeddings.pt")
        d = manifest.loc[z["session"]]
        n = z["train_size"]
        self.n = n
        self.sessions = sorted(d.index[:n])
        assert d.index.is_unique and d.fold.min() >= 0 and set(d.cohort) == {"ADNI"}
        assert set(d.subject_id.iloc[:n]).isdisjoint(d.subject_id.iloc[n:])
        if scope != "development":
            assert np.array_equal(d.fold.eq(int(scope[-1])).values, np.arange(len(d)) >= n)
        assert np.array_equal(z["y"].numpy(), pd.Index(classes).get_indexer(d.Group))
        self.x = torch.tensor(d[FEATURES].values, dtype=torch.float32, device="cuda")
        self.y = z["y"].cuda()
        w = torch.tensor(
            1 / d.iloc[:n].groupby("subject_id").Group.transform("size").values,
            dtype=torch.float32,
            device="cuda",
        )
        self.w = w / w.mean()
        self.model = Intermediate(
            b, classes, scope, self.sessions, start(b, t, ARCHS[0], scope)
        ).cuda()
        if b == "sfcn":
            self.maps = stem[torch.as_tensor(d.pos.to_numpy(), device="cuda")]
            self.v = z["vision"].cuda()
        else:
            maps = load(OUT / "trunk" / t / f"{scope}.pt")
            assert maps["session"] == z["session"]
            self.maps = maps["maps"].cuda()
            self.v = load(PRIOR / "cache" / t / f"{scope}.pt")["vision"].cuda()
        self.c = z["clinical"].cuda()
        self.desc = torch.cat([describe(self.model.vision, b, j) for j in self.maps.split(32)])
        p = self.model.vision.encoder.projection(self.desc)
        delta = (
            (self.model.vision.head(p).softmax(1) - self.model.vision.head(self.v).softmax(1))
            .abs()
            .max()
            .item()
        )
        assert delta < 0.003, (b, t, scope, delta)
        torch.testing.assert_close(
            self.model.clinical.encoder(self.x), self.c, atol=1e-4, rtol=1e-4
        )
        self.base = {
            k: deepcopy(m.state_dict()) for k, m in self.model.parts().items() if k != "head"
        }
        self.vid = torch.arange(n, len(d), device="cuda")

    def reset(self, a, mode):
        net = self.model
        state = start(self.b, self.t, a, self.scope)
        net.head = DropHead(len(self.classes), state["config"]).cuda()
        net.head.load_state_dict(state["head"])
        net.requires_grad_(False).eval()
        parts = net.parts()
        for k in self.base:
            parts[k].load_state_dict(self.base[k])
        torch.manual_seed(42)
        if mode == "frozen":
            return None
        active = ["head"]
        if mode != "clinical":
            active.append("projection")
        if mode != "projection":
            active.append("clinical")
        if mode in ("joint", "progressive"):
            active.append("tail")
        groups = []
        for k in active:
            parts[k].requires_grad_(k != "tail" or mode != "progressive")
            groups.append(dict(params=parts[k].parameters(), lr=RATES[k]))
        return torch.optim.AdamW(groups, weight_decay=0.01, fused=True)

    def logits(self, ix, mode, fp32=False):
        net = self.model
        v = self.v[ix]
        c = self.c[ix]
        if mode in ("joint", "progressive", "projection"):
            features = (
                self.desc[ix]
                if mode == "projection"
                else describe(net.vision, self.b, self.maps[ix], fp32)
            )
            v = net.vision.encoder.projection(features)
        if mode in ("joint", "progressive", "clinical"):
            c = net.clinical.encoder(self.x[ix])
        return net.fused(v, c)

    @torch.no_grad()
    def validate(self, mode):
        self.model.eval()
        p = torch.cat([self.logits(ix, mode) for ix in self.vid.split(64)]).softmax(1).cpu().numpy()
        return score(self.y[self.n :].cpu(), p)

    def run(self, a, mode, steps=24):
        opt = self.reset(a, mode)
        rows = []
        if mode == "frozen":
            if len(self.vid):
                metrics = self.validate(mode)
                ref = pd.read_csv(PRIOR / self.b / self.t / a / "folds.csv")
                expected = ref[
                    (ref.schedule == "C1")
                    & (ref.condition == "both")
                    & (ref.fold == int(self.scope[-1]))
                ].auroc.item()
                assert abs(metrics["auroc"] - expected) < 0.001
                rows.append(dict(mode=mode, steps=0, **metrics))
            return rows
        net = self.model
        scaler = torch.amp.GradScaler(
            "cuda", init_scale=128, enabled=self.b == "sfcn" and mode in ("joint", "progressive")
        )
        gen = torch.Generator(device="cuda").manual_seed(42)
        for step in range(1, steps + 1):
            if mode == "progressive" and step == 13:
                tail_of(net.vision, self.b).requires_grad_(True)
            net.head.train()
            ix = torch.randint(self.n, (32,), device="cuda", generator=gen)
            rng = torch.cuda.get_rng_state()
            for attempt in range(10):
                if attempt:
                    torch.cuda.set_rng_state(rng)
                opt.zero_grad(set_to_none=True)
                logits = self.logits(ix, mode, fp32=attempt == 9)
                loss = (F.cross_entropy(logits, self.y[ix], reduction="none") * self.w[ix]).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                try:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
                except RuntimeError as err:
                    if not scaler.is_enabled() or attempt == 9 or "non-finite" not in str(err):
                        raise
                    print(
                        "Retry", self.t, self.scope, a, mode, step, scaler.get_scale(), flush=True
                    )
                    scaler.update(new_scale=scaler.get_scale() / 2)
                    continue
                scaler.step(opt)
                scaler.update()
                break
            if step in HORIZONS and len(self.vid):
                rows.append(dict(mode=mode, steps=step, **self.validate(mode)))
        for k, layer in net.parts().items():
            if k == "head":
                continue
            changed = any(
                not torch.equal(p, self.base[k][name]) for name, p in layer.named_parameters()
            )
            assert changed == any(p.requires_grad for p in layer.parameters()), (mode, k, changed)
        return rows


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    assert (OUT / "starts.ok").exists()
    idx = read_index(MRI)
    d = pd.read_csv(ROOT / "manifest.csv").set_index("session").loc[idx.session]
    d["pos"] = np.arange(len(d))
    stem = torch.from_numpy(np.load(MRI / "stem.npy")).cuda()
    for b in BACKBONES:
        for classes in TASKS:
            t = "_".join(classes)
            for scope in SCOPES[:-1]:
                folder = OUT / "cv" / b / t / scope
                folder.mkdir(exist_ok=True, parents=True)
                if all((folder / (a + ".csv")).exists() for a in ARCHS):
                    continue
                study = Study(b, classes, scope, d, stem)
                for a in ARCHS:
                    path = folder / (a + ".csv")
                    if path.exists():
                        continue
                    rows = [r for mode in MODES for r in study.run(a, mode)]
                    table = pd.DataFrame(rows).assign(backbone=b, task=t, scope=scope, arch=a)
                    table.to_csv(path.with_suffix(".tmp"), index=False)
                    path.with_suffix(".tmp").replace(path)
                    print(b, t, scope, a, "complete", flush=True)
                del study
    results = pd.concat([pd.read_csv(p) for p in sorted((OUT / "cv").glob("*/*/*/*.csv"))])
    keys = ["backbone", "task", "arch", "mode", "steps"]
    assert len(results) == 2160 and results.groupby(keys).scope.nunique().eq(5).all()
    results.to_csv(OUT / "fold_scores.csv", index=False)
    means = (
        results.groupby(keys)[["auroc", "accuracy", "balanced_accuracy", "macro_f1"]]
        .mean()
        .reset_index()
    )
    means.to_csv(OUT / "means.csv", index=False)
    winners = means.sort_values(
        ["auroc", "steps", "mode"], ascending=[False, True, True]
    ).drop_duplicates(keys[:3])
    winners.to_csv(OUT / "selected.csv", index=False)
    assert len(winners) == 48
    for b in BACKBONES:
        for classes in TASKS:
            t = "_".join(classes)
            study = Study(b, classes, "development", d, stem)
            for a in ARCHS:
                path = OUT / "models" / b / t / (a + ".pt")
                if path.exists():
                    continue
                row = winners[
                    (winners.task == t) & (winners.backbone == b) & (winners.arch == a)
                ].iloc[0]
                mode = row["mode"]
                study.run(a, mode, int(row.steps))
                net = study.model.eval()
                c1 = start(b, t, a, "development")
                save(
                    dict(
                        backbone=b,
                        classes=classes,
                        arch=a,
                        mode=mode,
                        steps=int(row.steps),
                        sessions=study.sessions,
                        config=c1["config"],
                        head=net.head.state_dict(),
                        features=FEATURES,
                        rates=RATES,
                        state=net.state_dict(),
                        source_sha=sha(PRIOR / b / t / a / "C1.pt"),
                    ),
                    path,
                )
                print("model", b, t, a, mode, row.steps, flush=True)
            del study
    models = list((OUT / "models").glob("*/*/*.pt"))
    assert len(models) == 48
    (OUT / "lock.json").write_text(
        json.dumps({str(p): sha(p) for p in models + [OUT / "selected.csv"]}, indent=2)
    )
    print("48 final models locked", flush=True)


if __name__ == "__main__":
    main()
