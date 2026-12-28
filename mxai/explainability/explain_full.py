"""All eligible test visits, with MIRIAD baseline only. Fixed dementia-CN logit."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from mxai.explainability.explain_coalitions import branches, leader
from mxai.explainability.explain_controls import bank
from mxai.explainability.explain_precision import ROOT
from mxai.explainability.explain_setup import OUT, frame, read
from mxai.explainability.explain_spatial import down, grid, margin, regional
from mxai.intermediate.intermediate_train import FEATURES


def spatial(
    net: torch.nn.Module, b: str, x: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size]:
    """Return the margin, input gradient, resampled activation map and native map shape."""
    # Local activation x gradient summed across channels before taking magnitude.
    act = []
    bb = net.vision.encoder.backbone
    layer = bb.denseblock2 if b == "dense" else bb.feature_extractor[2]
    handle = layer.register_forward_hook(lambda m, i, a: act.append(a))
    u = x.detach().requires_grad_()
    y = margin(net, u, c)
    handle.remove()
    dx, g = torch.autograd.grad(y.sum(), (u, act[0]))
    v = (act[0].detach().float() * g.float()).sum(1, keepdim=True)
    shape = v.shape[2:]
    if b == "sfcn":
        v = F.interpolate(v, size=(160, 192, 160), mode="trilinear", align_corners=False)
        v = v[:, :, 3:156, 1:190, :159].flip(2).transpose(2, 4)
    return (
        y.detach(),
        dx,
        F.interpolate(v, size=(128,) * 3, mode="trilinear", align_corners=False),
        shape,
    )


def load_volume(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a scan and its Gaussian-blurred counterpart in model coordinates."""
    x = read(path)
    return x, gaussian_filter(x, 2.0)


def run(b: str) -> None:
    """Measure full-cohort regional perturbation effects for one MRI backbone."""
    torch.set_num_threads(1)
    ref = grid(read(OUT / "reference.nii.gz"))
    atlas = read(OUT / "atlas.nii.gz")
    brain = read(OUT / "template_mask.nii.gz") > 0
    coords, offsets = bank(atlas, brain)
    coord = torch.as_tensor(coords, device="cuda")
    masks = torch.cat(
        [grid(gaussian_filter((atlas == i).astype("float32"), 1.0)) for i in range(1, 15)]
    )
    labels = grid(atlas).long().flatten()
    d = frame()
    pilot = set(pd.read_csv(OUT / "spatial_sample.csv").session)
    for t in ["CN_Dementia", "CN_MCI_Dementia"]:
        root = ROOT / "full" / b / t
        root.mkdir(exist_ok=True, parents=True)
        net = branches(b, tuple(t.split("_")), leader(b, t))[0].eval().requires_grad_(False)
        df = pd.read_csv(OUT / "coalitions" / f"{b}_{t}.csv")
        df = df[df.baseline & (df.method == "intermediate") & (df.contrast == "Dementia-CN")].copy()
        df = df.sort_values(["cohort", "session"]).reset_index(drop=True)
        assert df.session.is_unique and len(df) == (997 if t == "CN_Dementia" else 1031)
        work = []
        for j, r in df.iterrows():
            path = root / f"{j:04}.npz"
            if not path.exists():
                work.append((j, r, path))
        start = monotonic()
        with ThreadPoolExecutor(2) as pool:
            pending = {}
            for step, (j, r, path) in enumerate(work):
                for idx in range(step, min(step + 4, len(work))):
                    if idx not in pending:
                        pending[idx] = pool.submit(
                            load_volume, d.loc[work[idx][1].session, "processed_path"]
                        )
                raw, bl = pending.pop(step).result()
                x, blur = grid(raw), grid(bl)
                c = torch.tensor(d.loc[r.session, FEATURES].to_numpy("float32"), device="cuda")[
                    None
                ]
                y, dx, cam, shape = spatial(net, b, x, c)
                diff = abs(y.item() - r.margin)
                assert diff < 0.02, (b, t, j, diff)
                data = {
                    "session": r.session,
                    "subject": r.subject_id,
                    "cohort": r.cohort,
                    "group": r.group,
                    "drift": diff,
                    "shape": shape,
                }
                if r.session in pilot:
                    data["cam_map"] = down(cam)
                with torch.no_grad():
                    for key, val in [("input", dx * (x - ref)), ("cam", cam), ("anatomy", x - ref)]:
                        data[key] = regional(val, labels)[1]
                    energy = (blur - x).abs().flatten()[coord].mean(1)
                    pick = torch.argsort(abs(energy[1:] - energy[0]))[:8].cpu().tolist()
                    controls = torch.cat(
                        [masks[:1].roll(offsets[k + 1], dims=(2, 3, 4)) for k in pick]
                    )
                    delta = torch.cat(
                        [(blur - x) * masks, (ref - x) * masks, (blur - x) * controls]
                    )
                    v = torch.cat(
                        [net.vision.encoder(batch) for batch in torch.cat([x, x + delta]).split(8)]
                    )
                    # Leave each observed feature at its training median in turn.
                    cc = c.repeat(9, 1)
                    ids = torch.arange(7, device="cuda")
                    cc[ids + 1, ids] = net.clinical.encoder.median
                    cc[-1] = net.clinical.encoder.median
                    tab = net.clinical.encoder(cc)
                    logits = net.fused(v.repeat_interleave(9, 0), tab.repeat(len(v), 1))
                    scores = (logits[:, -1] - logits[:, 0]).reshape(len(v), 9)
                    effects = scores[:1] - scores[1:]
                    data["batch_drift"] = abs(scores[0, 0].item() - y.item())
                    data["effects"] = effects.cpu().numpy()
                    data["energy"] = delta.abs().flatten(1).sum(1).cpu().numpy()
                    data["observed"] = torch.isfinite(c[0]).cpu().numpy()
                    assert all(
                        np.isfinite(data[k]).all() for k in ["effects", "input", "cam", "energy"]
                    )
                with path.with_suffix(".tmp").open("wb") as fp:
                    np.savez(fp, **data)
                path.with_suffix(".tmp").replace(path)
                if step % 5 == 0 or j + 1 == len(df):
                    print(
                        b,
                        t,
                        j + 1,
                        "/",
                        len(df),
                        r.cohort,
                        shape,
                        round((monotonic() - start) / (step + 1), 3),
                        "s/case",
                        flush=True,
                    )


if __name__ == "__main__":
    run(sys.argv[1])
