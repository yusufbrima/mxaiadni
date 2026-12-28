"""Independent integration check on cases exceeding the precision tolerance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from mxai.explainability.explain_coalitions import branches, leader
from mxai.explainability.explain_precision import ROOT
from mxai.explainability.explain_setup import OUT, frame, read
from mxai.explainability.explain_spatial import DEST, down, grid, ig
from mxai.explainability.explain_summary import corr
from mxai.intermediate.intermediate_train import FEATURES


def run() -> None:
    """Repeat integration at higher resolution for maps above the error tolerance."""
    torch.set_num_threads(1)
    sample = pd.read_csv(OUT / "spatial_sample.csv").set_index("session")
    ref = grid(read(OUT / "reference.nii.gz"))
    d = frame()
    rows = []
    for sub in sorted((ROOT / "precision").glob("*/*")):
        files = sorted(sub.glob("*.npz"))
        assert len(files) == 48
        b, t = sub.parts[-2:]
        net = None
        for p in files:
            z = np.load(DEST / b / t / p.name)
            a = np.load(p)
            sid = z["session"].item()
            for k in ["ig", "alt_ig"]:
                if k not in a:
                    continue
                change = float(
                    z["net_change"] if k == "ig" else z["alt_score"] - z["reference_score"]
                )
                err = abs(float(a[k + "_sum"]) - change)
                tol = 0.05 + 0.10 * abs(change)
                if err <= tol:
                    continue
                dst = ROOT / "refine" / b / t / (p.stem + "_" + k + ".npz")
                dst.parent.mkdir(exist_ok=True, parents=True)
                if not dst.exists():
                    if net is None:
                        net = (
                            branches(b, tuple(t.split("_")), leader(b, t))[0]
                            .eval()
                            .requires_grad_(False)
                        )
                    x = grid(read(sample.loc[sid, "processed_path" if k == "ig" else "alternate"]))
                    c = torch.tensor(d.loc[sid, FEATURES].to_numpy("float32"), device="cuda")[None]
                    val = ig(net, x, c, ref, 256)
                    assert torch.isfinite(val).all()
                    with dst.with_suffix(".tmp").open("wb") as fp:
                        np.savez(fp, session=sid, vol=down(val), total=val.sum().item())
                    dst.with_suffix(".tmp").replace(dst)
                v = np.load(dst)
                assert v["session"] == sid
                err2 = abs(v["total"] - change)
                mask = z["brain_mask"]
                rows.append(
                    [
                        b,
                        t,
                        str(z["cohort"]),
                        k,
                        err,
                        err2,
                        float(err2 <= tol),
                        corr(a[k][mask], v["vol"][mask]),
                    ]
                )
                print(b, t, k, len(rows), round(float(err2), 5), flush=True)
    pd.DataFrame(
        rows,
        columns=[
            "backbone",
            "task",
            "cohort",
            "scan",
            "error64",
            "error256",
            "pass256",
            "agreement",
        ],
    ).groupby(["backbone", "task", "cohort", "scan"]).agg(
        n=("pass256", "size"),
        passed=("pass256", "sum"),
        error64=("error64", "median"),
        error256=("error256", "median"),
        agreement=("agreement", "median"),
    ).to_csv(ROOT / "aggregates" / "refinement.csv")


if __name__ == "__main__":
    run()
