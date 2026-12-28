"""Test one residual IG failure and quantify the effect of excluding that case."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from mxai.explainability.explain_analysis import PUB
from mxai.explainability.explain_coalitions import branches, leader
from mxai.explainability.explain_precision import ROOT
from mxai.explainability.explain_setup import OUT, frame, read
from mxai.explainability.explain_spatial import DEST, down, grid, ig
from mxai.explainability.explain_summary import corr
from mxai.intermediate.intermediate_train import FEATURES


def check() -> None:
    """Recompute the remaining integration outlier and its influence on the pilot estimate."""
    d = pd.read_csv(ROOT / "private_precision.csv")
    sample = pd.read_csv(OUT / "spatial_sample.csv").set_index("session")
    r = frame()
    results = []
    for _, row in d[d.pass64.eq(0)].iterrows():
        b, t = row.backbone, row.task
        path = next(p for p in (DEST / b / t).glob("*.npz") if np.load(p)["session"] == row.session)
        z = np.load(path)
        a = np.load(ROOT / "refine" / b / t / (path.stem + "_ig.npz"))
        assert a["session"] == row.session
        tol = 0.05 + 0.10 * abs(float(z["net_change"]))
        if abs(float(a["total"] - z["net_change"])) <= tol:
            continue
        net = branches(b, tuple(t.split("_")), leader(b, t))[0].eval().requires_grad_(False)
        x = grid(read(sample.loc[row.session, "processed_path"]))
        ref = grid(read(OUT / "reference.nii.gz"))
        c = torch.tensor(r.loc[row.session, FEATURES].to_numpy("float32"), device="cuda")[None]
        val = ig(net, x, c, ref, 1024)
        err = abs(float(val.sum().item() - z["net_change"]))
        m = z["brain_mask"]
        subset = d[(d.backbone == b) & (d.task == t) & (d.cohort == row.cohort)]
        results.append(
            {
                "backbone": b,
                "task": t,
                "cohort": row.cohort,
                "tolerance": tol,
                "error1024": err,
                "pass1024": int(err <= tol),
                "agreement": corr(a["vol"][m], down(val)[m]),
                "median_blur": subset.blur64.median(),
                "median_without": subset[subset.session != row.session].blur64.median(),
            }
        )
    pd.DataFrame(results).to_csv(PUB / "numerical_sensitivity.csv", index=False)
    print(results)


if __name__ == "__main__":
    check()
