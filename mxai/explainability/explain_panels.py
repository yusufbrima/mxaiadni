"""Compute the original three-model illustration series from locked checkpoints."""

import json
import math

import numpy as np
import pandas as pd
import torch

from mxai.dropout.dropout_train import DropHead
from mxai.explainability.explain_coalitions import branches, leader
from mxai.explainability.explain_setup import OUT, REV, read
from mxai.explainability.explain_spatial import F, grid
from mxai.intermediate.intermediate_train import FEATURES, PRIOR, load, restore, sha
from mxai.intermediate.intermediate_train import OUT as MODELS

C = ["CN", "MCI", "Dementia"]
T = "_".join(C)
D = OUT / "panels"
D.mkdir(exist_ok=True)
A = ["vision", "concat", "attention"]
H = ["ADNI", "OASIS3"]


def cases(h, classes=None):
    d = pd.read_csv(OUT / "spatial_sample.csv")
    return d[d.cohort == h].drop_duplicates("Group").set_index("Group").loc[classes or labels(h)]


def shap7(fn, x, m):
    ids = torch.arange(128, device=x.device)
    bit = 2 ** torch.arange(7, device=x.device)
    bits = (ids[:, None] & bit) > 0
    val = fn(torch.where(bits[None], x[:, None], m).reshape(-1, 7)).reshape(len(x), 128, -1)
    weights = torch.tensor([1 / (7 * math.comb(6, i)) for i in range(7)], device=x.device)
    out = []
    for j in range(7):
        i = ids[~bits[:, j]]
        out.append(
            ((val[:, i + bit[j]] - val[:, i]) * weights[bits[i].sum(1)][None, :, None]).sum(1)
        )
    s = torch.stack(out, 1)
    torch.testing.assert_close(s.sum(1), val[:, -1] - val[:, 0], atol=2e-5, rtol=1e-5)
    return s


from mxai.explainability.category_models import WIN

SELECTED = OUT / "cohort_panels"


def labels(h):
    return ["CN", "Dementia"] if h == "MIRIAD" else C


def vision_choice(h):
    t = "_".join(labels(h))
    root = REV / "fusion_study"
    candidates = {}
    for model, source in [
        ("sfcn", root),
        ("dense", root / "dense_late" if h == "MIRIAD" else root),
    ]:
        d = pd.read_csv(source / "statistics.csv")
        row = d[
            (d.cohort == h) & (d.task == t) & (d.model == ("vision" if model == "sfcn" else model))
        ]
        assert len(row) == 1
        candidates[model] = row.auroc.iloc[0]
    return max(candidates, key=candidates.get), candidates


def to_grid(a, sfcn):
    if sfcn:
        a = F.interpolate(a, size=(160, 192, 160), mode="trilinear", align_corners=False)
        a = a[:, :, 3:156, 1:190, :159].flip(2).transpose(2, 4)
    return F.interpolate(a, size=(128,) * 3, mode="trilinear", align_corners=False)


def run():
    SELECTED.mkdir(exist_ok=True)
    from mxai.explainability.explain_setup import frame

    f = frame()
    import hashlib

    for h in ["MIRIAD", *H]:
        C = labels(h)
        T = "_".join(C)
        for arch in A:
            sel = WIN.loc[T, arch]
            b = vision_choice(h)[0] if arch == "vision" else sel.backbone
            sfcn = b == "sfcn"
            if arch == "vision":
                net = branches(b, C, leader(b, T))[1].vision
            elif sel.schedule == "adapted":
                path = MODELS / "models" / b / T / (arch + ".pt")
                assert sha(path) == json.loads((MODELS / "lock.json").read_text())[str(path)]
                net = restore(path).cuda()
                fused = net.fused
            else:
                assert b == "dense" and sel.schedule in ["C5", "C6"]
                net = branches(b, C, arch)[1]
                path = PRIOR / b / T / arch / (sel.schedule + ".pt")
                assert sha(path) == json.loads((PRIOR / "lock.json").read_text())[str(path)]
                state = load(path)
                head = DropHead(3, state["config"])
                head.load_state_dict(state["head"])
                head.cuda().eval().requires_grad_(False)

                def fused(v, tab):
                    return head(v, tab, net.vision.head(v), net.clinical.head(tab))

            net.requires_grad_(False).eval()
            enc = net.encoder if arch == "vision" else net.vision.encoder
            for label, s in cases(h).iterrows():
                dest = SELECTED / f"{h}_{arch}_{label}.npz"
                if dest.exists():
                    continue
                x = grid(read(s.processed_path)).requires_grad_()
                c = torch.tensor(f.loc[s.session, FEATURES].to_numpy("float32"), device="cuda")[
                    None
                ]
                fn = (
                    net
                    if arch == "vision"
                    else lambda u: fused(
                        net.vision.encoder(u), net.clinical.encoder(c.expand(len(u), -1))
                    )
                )
                acts = []
                handle = (
                    enc.backbone.feature_extractor[5] if sfcn else enc.backbone.denseblock4
                ).register_forward_hook(lambda m, i, o: acts.append(o))
                y = fn(x)[0]
                handle.remove()
                k = int(y.argmax())
                p = y.detach().softmax(0).cpu().numpy()
                a = acts[0]
                (g,) = torch.autograd.grad(y[k], a)
                a, g = a.detach().float(), g.float()
                dims = (2, 3, 4)
                alpha = g.square() / (2 * g.square() + a.sum(dims, keepdim=True) * g.pow(3) + 1e-6)
                w = (alpha * g.relu()).sum(dims, keepdim=True)
                grad = (w * a).sum(1, keepdim=True).relu()
                with torch.no_grad():
                    sh = []
                    if arch != "vision":
                        pred = np.load(
                            (MODELS if sel.schedule == "adapted" else PRIOR)
                            / "predictions"
                            / f"{h}-{T}-{b}-{arch}.npz"
                        )
                        q = pred["p" if sel.schedule == "adapted" else sel.schedule + "_both"][
                            pred["session"] == s.session
                        ][0]
                        print(h, arch, label, "probability drift", abs(p - q).max())
                        assert k == q.argmax() and abs(p - q).max() < 0.015
                        v = enc(x)
                        sh = (
                            shap7(
                                lambda t: fused(v.expand(len(t), -1), net.clinical.encoder(t)),
                                c,
                                net.clinical.encoder.median,
                            )[0, :, k]
                            .cpu()
                            .numpy()
                        )
                    else:
                        df = pd.read_csv(OUT / "coalitions" / f"{b}_{T}.csv")
                        for r in df[
                            (df.session == s.session) & (df.method == "vision")
                        ].itertuples():
                            hi, lo = r.contrast.split("-")
                            assert abs(float(y[C.index(hi)] - y[C.index(lo)]) - r.margin) < 0.02
                    scores = []
                    for chunk in a[0, :, None].split(8 if sfcn else 16):
                        mask = to_grid(chunk, sfcn)
                        mask -= mask.amin(dims, keepdim=True)
                        mask /= mask.amax(dims, keepdim=True).clamp_min(1e-9)
                        scores.append(fn(x * mask)[:, k])
                    score = (torch.cat(scores).softmax(0)[:, None, None, None] * a[0]).sum(0).relu()
                    np.savez(
                        dest,
                        session=s.session,
                        image_hash=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest(),
                        clinical_hash=hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest(),
                        p=p,
                        sh=sh,
                        backbone=b,
                        schedule=sel.schedule,
                        grad=grad.cpu().numpy().squeeze(),
                        score=score.cpu().numpy(),
                    )
                    print(h, arch, label, "done", grad.max().item(), score.max().item())


if __name__ == "__main__":
    run()
