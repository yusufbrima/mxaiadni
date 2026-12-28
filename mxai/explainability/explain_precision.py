"""Pilot refinement. Keep prior measurements for paired numerical comparison."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn

from mxai.explainability.explain_coalitions import branches, leader
from mxai.explainability.explain_setup import OUT, frame, read
from mxai.explainability.explain_spatial import DEST, down, grad, grid, ig, regional
from mxai.explainability.explain_summary import corr
from mxai.intermediate.intermediate_train import FEATURES

ROOT = OUT / "validation"


def cascade(model: torch.nn.Module, b: str) -> list[torch.nn.Module]:
    """Snapshot the model after each cumulative parameter reset."""
    rng = torch.random.get_rng_state()
    torch.manual_seed(42)
    net = deepcopy(model)
    bb = net.vision.encoder.backbone
    modules = list((bb.feature_extractor if b == "sfcn" else bb).children())
    stages = [[net.head], [net.vision.encoder.projection], modules[-2:], modules[:-2]]
    saved = []
    for stage in stages:
        for part in stage:
            for m in part.modules():
                if isinstance(m, (nn.Linear, nn.Conv3d, nn.LayerNorm, nn.BatchNorm3d)):
                    m.reset_parameters()
                elif isinstance(m, nn.MultiheadAttention):
                    m._reset_parameters()
        saved.append(deepcopy(net).eval().requires_grad_(False))
    torch.random.set_rng_state(rng)
    return saved


def run() -> None:
    """Compare integration accuracy and spatial stability across the fixed pilot sample."""
    torch.set_num_threads(1)
    d = frame()
    ref = grid(read(OUT / "reference.nii.gz"))
    labels = grid(read(OUT / "atlas.nii.gz")).long().flatten()
    sample = pd.read_csv(OUT / "spatial_sample.csv").set_index("session")
    for folder in sorted(DEST.glob("*/*")):
        b, t = folder.parts[-2:]
        root = ROOT / "precision" / b / t
        root.mkdir(parents=True, exist_ok=True)
        model = branches(b, tuple(t.split("_")), leader(b, t))[0].requires_grad_(False).eval()
        nets = cascade(model, b)
        for j, path in enumerate(sorted(folder.glob("*.npz"))):
            dst = root / path.name
            if dst.exists():
                continue
            z = np.load(path)
            sid = z["session"].item()
            case = sample.loc[sid]
            x = grid(read(case.processed_path))
            c = torch.tensor(d.loc[sid, FEATURES].to_numpy("float32"), device="cuda")[None]
            mask = z["brain_mask"]
            data = {"session": sid}
            for key, u in [("ig", x)] + (
                [("alt_ig", grid(read(case.alternate)))] if "alt_ig" in z else []
            ):
                a = ig(model, u, c, ref, 64)
                assert torch.isfinite(a).all()
                data[key] = down(a)
                data[key + "_sum"] = a.sum().item()
                data["roi_" + key] = regional(a, labels)
                data[key + "_agreement"] = corr(data[key][mask], z[key][mask])
            for step, net in enumerate(nets):
                _, g = grad(net, x, c)
                m = down(g * (x - ref))
                data["random_" + str(step)] = corr(z["input"][mask], m[mask])
                if step == 3:
                    data["random_map"] = m
            with dst.with_suffix(".tmp").open("wb") as fp:
                np.savez_compressed(fp, **data)
            dst.with_suffix(".tmp").replace(dst)
            print(b, t, j + 1, "/ 48", flush=True)


if __name__ == "__main__":
    run()
