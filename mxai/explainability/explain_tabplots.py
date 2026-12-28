"""Compute neural clinical attributions for comparison with the tree classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from mxai.explainability.explain_panels import C, D, H, T, shap7
from mxai.explainability.explain_setup import OUT, frame
from mxai.fusion.paired_fusion import load_paired
from mxai.intermediate.intermediate_train import FEATURES


def run() -> None:
    """Cache neural classifier Shapley values and Integrated Gradients by visit and class."""
    D.mkdir(mode=0o700, parents=True, exist_ok=True)
    model = load_paired(C).clinical.eval().requires_grad_(False)
    f = frame()
    m = model.encoder.median
    for h in H:
        d = f[f.cohort == h]
        x = torch.tensor(d[FEATURES].to_numpy("float32"))
        s = shap7(model, x, m)
        diff = model(x) - model(m[None])
        delta = torch.where(x.isnan(), m, x) - m
        ig = []
        for z in delta.split(32):
            alpha = (torch.arange(1024) + 0.5) / 1024
            a = (m + z[:, None] * alpha[None, :, None]).requires_grad_()
            y = model(a.reshape(-1, 7)).reshape(len(z), -1, 3)
            ig.append(
                torch.stack(
                    [
                        torch.autograd.grad(y[:, :, j].sum(), a, retain_graph=True)[0].mean(1) * z
                        for j in range(3)
                    ],
                    2,
                )
            )
        ig = torch.cat(ig)
        err = abs(ig.sum(1) - diff)
        print(h, len(d), err.max().item(), err.mean().item())
        assert err.max() < 0.05
        df = pd.read_csv(OUT / "coalitions" / f"dense_{T}.csv")
        for key, g in df[(df.method == "clinical") & (df.cohort == h)].groupby("contrast"):
            hi, lo = map(C.index, key.split("-"))
            np.testing.assert_allclose(
                s[:, :, hi] - s[:, :, lo], g.set_index("session").loc[d.index, FEATURES], atol=1e-4
            )
        np.savez(
            D / f"{h}_clinical.npz",
            values=x.numpy(),
            sh=s.numpy(),
            ig=ig.numpy(),
            weight=(1 / d.groupby("subject_id").subject_id.transform("size")).to_numpy(),
        )


if __name__ == "__main__":
    run()
