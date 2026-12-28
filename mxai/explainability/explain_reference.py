"""Compare the mean CN image with eight single-participant CN reference images."""

from __future__ import annotations

import os
from functools import partial

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from mxai.explainability.explain_coalitions import (
    MODELS,
    OUT,
    PRIOR,
    REV,
    TASKS,
    branches,
    describe,
    leader,
    read,
    stack_logits,
)


def _margins(
    v: torch.Tensor,
    u: torch.Tensor,
    *,
    model: torch.nn.Module,
    orig: torch.nn.Module,
    ca: torch.Tensor,
    co: torch.Tensor,
    stack: LogisticRegression,
    heads: dict[str, torch.nn.Module],
) -> dict[str, tuple[torch.Tensor, ...]]:
    """Return dementia minus CN scores for observed and reference clinical inputs."""
    v = v.repeat(2, 1)
    u = u.repeat(2, 1)
    vl, cl = orig.vision.head(u), orig.clinical.head(co)
    scores = {
        "intermediate": model.fused(v, ca),
        "stack": stack_logits(stack, vl, cl),
    }
    scores.update({k: h(u, co, vl, cl) for k, h in heads.items()})
    return {k: (p[:, -1] - p[:, 0]).chunk(2) for k, p in scores.items()}


@torch.no_grad()
def main() -> None:
    """Recompute MRI shares with the mean reference and each individual control scan."""
    from mxai.intermediate.intermediate_train import load

    torch.set_num_threads(1)
    os.umask(0o077)
    subjects = pd.read_csv(OUT / "reference_sessions.csv").iloc[:8]
    manifest = (
        pd.read_csv(REV / "foundation" / "manifest.csv").set_index("session").loc[subjects.session]
    )
    assert set(manifest.split) == {"train"} and set(manifest.Group) == {"CN"}
    refs = torch.tensor(
        np.stack([read(OUT / "reference.nii.gz")] + [read(f) for f in manifest.processed_path])[
            :, None
        ],
        device="cuda",
    )
    groups = []
    for classes in TASKS[:2]:
        task = "_".join(classes)
        for b in ["dense", "sfcn"]:
            model, orig, stack, heads = branches(b, classes, leader(b, task))

            def encode(net: torch.nn.Module) -> torch.Tensor:
                """Encode reference scans in pairs to limit GPU memory use."""
                return torch.cat([net.vision.encoder(x) for x in refs.split(2)])

            am = encode(model)
            om = encode(orig)
            for cohort in ["ADNI", "OASIS3", "MIRIAD"]:
                if cohort == "MIRIAD" and len(classes) == 3:
                    continue
                feat = load(MODELS / "features" / cohort / (task + ".pt"))
                z = load(PRIOR / "evaluation_cache" / cohort / (task + ".pt"))
                ix = torch.tensor(z["baseline"])
                maps = feat[b][ix].cuda()
                va = torch.cat(
                    [
                        model.vision.encoder.projection(describe(model.vision, b, m))
                        for m in maps.split(32)
                    ]
                )
                vo = z["xs"][0 if b == "sfcn" else 4][ix].cuda()
                c = feat["x"][ix].cuda()
                med = model.clinical.encoder.median.expand_as(c)
                ca = model.clinical.encoder(torch.cat([c, med]))
                co = orig.clinical.encoder(torch.cat([c, med]))

                margins = partial(
                    _margins, model=model, orig=orig, ca=ca, co=co, stack=stack, heads=heads
                )
                full = margins(va, vo)
                for j in range(len(refs)):
                    base = margins(am[j].expand_as(va), om[j].expand_as(vo))
                    for key, (s11, s10) in full.items():
                        s01, s00 = base[key]
                        image = 0.5 * ((s11 - s01) + (s10 - s00))
                        tab = 0.5 * ((s11 - s10) + (s01 - s00))
                        f = pd.DataFrame(
                            {
                                "subject_id": np.array(z["ids"])[ix.numpy()],
                                "image": image.abs().cpu().numpy(),
                                "tab": tab.abs().cpu().numpy(),
                            }
                        )
                        av = f.groupby("subject_id").mean()
                        ratio = av.image.mean() / (av.image.mean() + av.tab.mean())
                        groups.append(
                            {
                                "cohort": cohort,
                                "task": task,
                                "backbone": b,
                                "method": key,
                                "reference": j,
                                "share": ratio,
                            }
                        )
                print(b, task, cohort, "reference comparison complete", flush=True)
    s = pd.DataFrame(groups)
    keys = ["cohort", "task", "backbone", "method"]
    prior = pd.read_csv(OUT / "attribution_summary.csv")
    comp = s[s.reference == 0].merge(
        prior[prior.contrast == "Dementia-CN"], on=keys, validate="one_to_one"
    )
    np.testing.assert_allclose(comp.share, comp.MRI_share, atol=0.001)
    s.to_csv(OUT / "reference_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
