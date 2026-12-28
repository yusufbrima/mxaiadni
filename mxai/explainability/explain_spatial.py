"""Paired 3D attribution pilot. All target scores are fixed logit margins."""

from __future__ import annotations

import os
from collections.abc import Sequence
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from mxai.explainability.explain_coalitions import branches, leader
from mxai.explainability.explain_setup import OUT, frame, read
from mxai.intermediate.intermediate_train import FEATURES, tail_of

DEST = OUT / "spatial"
STEPS = 16


def grid(x: np.ndarray) -> torch.Tensor:
    """Add batch and channel dimensions to a volume on the GPU."""
    return torch.as_tensor(x.copy(), device="cuda", dtype=torch.float32)[None, None]


def margin(net: torch.nn.Module, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Subtract the CN logit from the dementia logit for each MRI in the batch."""
    p = net(x, c.expand(len(x), -1))
    return p[:, -1] - p[:, 0]


def grad(
    net: torch.nn.Module, x: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached diagnostic margins and their gradients with respect to the MRI."""
    v = x.detach().requires_grad_(True)
    y = margin(net, v, c)
    (g,) = torch.autograd.grad(y.sum(), v)
    if not torch.isfinite(g).all():
        raise ArithmeticError("Nonfinite MRI gradient")
    return y.detach(), g.detach()


def ig(
    net: torch.nn.Module, x: torch.Tensor, c: torch.Tensor, ref: torch.Tensor, steps: int = STEPS
) -> torch.Tensor:
    """Integrate MRI gradients along the reference-to-scan path with clinical inputs fixed."""
    delta = x - ref
    g = torch.zeros_like(x)
    for alpha in ((torch.arange(steps, device="cuda") + 0.5) / steps).split(4):
        _, dx = grad(net, ref + alpha[:, None, None, None, None] * delta, c)
        g += dx.sum(0, keepdim=True)
    return delta * (g / steps)


def reset(net: torch.nn.Module, b: str) -> torch.nn.Module:
    """Reset a copy of the model for a spatial attribution sanity check."""
    torch.manual_seed(42)
    rnd = deepcopy(net)
    for module in [rnd.head, rnd.vision.encoder.projection, tail_of(rnd.vision, b)]:
        for layer in module.modules():
            if isinstance(
                layer, (torch.nn.Linear, torch.nn.Conv3d, torch.nn.LayerNorm, torch.nn.BatchNorm3d)
            ):
                layer.reset_parameters()
            if isinstance(layer, torch.nn.MultiheadAttention):
                layer._reset_parameters()
    return rnd.requires_grad_(False).eval()


def down(a: torch.Tensor) -> np.ndarray:
    """Pool absolute attribution over four-voxel blocks and flatten for rank comparisons."""
    return F.avg_pool3d(a.abs(), 4).flatten().cpu().numpy()


def regional(a: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """Sum signed and absolute voxel contributions in each of the 14 labelled regions."""
    vals = a.flatten()
    return (
        torch.stack(
            [torch.bincount(labels, weights=part, minlength=15)[1:] for part in (vals, vals.abs())]
        )
        .cpu()
        .numpy()
    )


def run(b: str, classes: Sequence[str]) -> None:
    """Evaluate pilot gradients, masking and perturbations for one backbone and task."""
    task = "_".join(classes)
    folder = DEST / b / task
    folder.mkdir(exist_ok=True, parents=True)
    a = leader(b, task)
    model, orig, _, heads = branches(b, classes, a)
    model.requires_grad_(False)
    orig.requires_grad_(False)
    rnd = reset(model, b)
    d = frame()
    sample = pd.read_csv(OUT / "spatial_sample.csv")
    if len(classes) == 3:
        sample = sample[sample.cohort != "MIRIAD"]
    else:
        sample = sample[sample.Group != "MCI"]
    ref = grid(read(OUT / "reference.nii.gz"))
    labels = grid(read(OUT / "atlas.nii.gz")).long().flatten()
    brain = grid(read(OUT / "template_mask.nii.gz")).bool()
    med = model.clinical.encoder.median[None, :]
    evidence = pd.read_csv(OUT / "coalitions" / f"{b}_{task}.csv")
    evidence = evidence[
        (evidence.method == "intermediate") & (evidence.contrast == "Dementia-CN")
    ].set_index("session")
    masks = torch.cat(
        [
            grid(
                gaussian_filter(
                    (labels.reshape(128, 128, 128).cpu().numpy() == i).astype("float32"), 1.0
                )
            )
            for i in range(1, 15)
        ]
    )
    for j, (_, r) in enumerate(sample.iterrows()):
        path = folder / f"{j:03}.npz"
        if path.exists():
            continue
        c = torch.tensor(d.loc[r.session, FEATURES].to_numpy(dtype="float32"), device="cuda")[
            None, :
        ]
        x = grid(read(r.processed_path))
        y, dx = grad(model, x, c)
        expected = evidence.loc[r.session]
        assert abs(y.item() - expected.margin) < 0.02, (r.cohort, task, y.item(), expected.margin)
        xref = margin(model, ref, c).item()
        maps = {"input": dx * (x - ref), "ig": ig(model, x, c, ref)}
        for key, net, t in [("randomized", rnd, c), ("median", model, med)]:
            _, g = grad(net, x, t)
            maps[key] = g * (x - ref)
        # Compare two dropout schedules using the same masking and the original frozen branches.
        u = x.detach().requires_grad_(True)
        v = orig.vision.encoder(u)
        tab = orig.clinical.encoder(c)
        vl = orig.vision.head(v)
        cl = orig.clinical.head(tab)
        for name, head in heads.items():
            for cond in ["both", "vision", "clinical"]:
                l = head(v, tab, vl, cl, condition=cond)
                (g,) = torch.autograd.grad((l[:, -1] - l[:, 0]).sum(), u, retain_graph=True)
                if cond == "clinical":
                    assert g.count_nonzero().item() == 0
                else:
                    maps[name + "_" + cond] = g * (x - ref)
        (g,) = torch.autograd.grad((vl[:, -1] - vl[:, 0]).sum(), u)
        maps["vision"] = g * (x - ref)
        result = {
            "session": r.session,
            "subject_id": r.subject_id,
            "group": r.Group,
            "cohort": r.cohort,
            "score": y.item(),
            "reference_score": xref,
            "net_change": y.item() - xref,
            "ig_sum": maps["ig"].sum().item(),
            "repeat_type": str(r.repeat_type),
        }
        if len(classes) == 2:
            alt = grid(read(r.alternate))
            ay, ag = grad(model, alt, c)
            result["alt_score"] = ay.item()
            maps["alt_input"] = ag * (alt - ref)
            maps["alt_ig"] = ig(model, alt, c, ref)
            result["alt_ig_sum"] = maps["alt_ig"].sum().item()
        for name, vol in maps.items():
            assert torch.isfinite(vol).all()
            result[name] = down(vol)
            result["roi_" + name] = regional(vol, labels)
            result["outside_" + name] = float(
                vol[~brain].abs().sum() / vol.abs().sum().clamp_min(1e-16)
            )
        # Paired signed interventions on the deployed output. Soft boundaries reduce edge artifacts.
        with torch.no_grad():
            blur = grid(gaussian_filter(x.cpu().numpy()[0, 0], sigma=2))
            for key, other in [("replace", ref), ("blur", blur)]:
                perturb = (other - x) * masks
                score = torch.cat([margin(model, x + z, c) for z in perturb.split(4)])
                result[key] = (y - score).cpu().numpy()
                result[key + "_change"] = perturb.abs().flatten(1).sum(1).cpu().numpy()
                result[key + "_linear"] = -(dx * perturb).flatten(1).sum(1).cpu().numpy()
            result["anatomy"] = down(x - ref)
            result["roi_anatomy"] = regional(x - ref, labels)
            result["brain_mask"] = down(brain.float()) > 0.5
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **result)
        path.with_suffix(".tmp").replace(path)
        print(b, task, j + 1, "/", len(sample), r.cohort, r.Group, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    for classes in [("CN", "Dementia"), ("CN", "MCI", "Dementia")]:
        for b in ["dense", "sfcn"]:
            run(b, classes)
