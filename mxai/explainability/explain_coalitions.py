"""Exact reference-based attribution of the MRI group and seven clinical inputs."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from mxai.dropout.dropout_train import DropHead
from mxai.explainability.explain_setup import OUT, REV, read
from mxai.fusion.paired_fusion import load_paired
from mxai.intermediate.intermediate_train import (
    FEATURES,
    PRIOR,
    TASKS,
    describe,
    load,
    restore,
    sha,
)
from mxai.intermediate.intermediate_train import OUT as MODELS
from mxai.models.medicalnet_vision import load_vision

LATE = REV / "fusion_study"
PLAYERS = ["MRI"] + list(FEATURES)
METHODS = ["intermediate", "stack", "C1", "C7", "clinical", "vision"]


def leader(b: str, task: str) -> str:
    """Choose the intermediate fusion architecture by development AUROC within a backbone and task."""
    s = pd.read_csv(MODELS / "selected.csv")
    d = s[(s.task == task) & (s.backbone == b)]
    return d.loc[d.auroc.idxmax(), "arch"]


def design() -> tuple[torch.Tensor, np.ndarray]:
    """Return the 128 clinical masks and the eight-by-256 matrix of Shapley weights."""
    # Bit 7 denotes MRI, bits 0..6 clinical variables. Values 0,127,128,255 are the modality corners.
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    matrix = np.zeros((8, 256))
    for i, bit in enumerate([7, *range(7)]):
        for j in np.flatnonzero(~bits[:, bit]):
            w = 1 / (8 * math.comb(7, int(bits[j].sum())))
            matrix[i, j] -= w
            matrix[i, j + (1 << bit)] += w
    target = np.zeros(256)
    target[[0, -1]] = [-1, 1]
    np.testing.assert_allclose(matrix.sum(0), target, atol=1e-13)
    return torch.tensor(bits[:128, :7], device="cuda"), matrix


def branches(
    b: str, classes: Sequence[str], a: str, *, device: torch.device | str = "cuda"
) -> tuple[torch.nn.Module, torch.nn.Module, LogisticRegression, dict[str, DropHead]]:
    """Check the locked model files and load adapted, original, stacking and dropout branches."""
    task = "_".join(classes)
    path = MODELS / "models" / b / task / (a + ".pt")
    assert sha(path) == json.loads((MODELS / "lock.json").read_text())[str(path)]
    model = restore(path).to(device).eval()
    orig = load_paired(classes)
    if b == "dense":
        orig.vision = load_vision(
            "dense_tuned", classes, "development", training_sessions=load(path)["sessions"]
        )
    orig.to(device).eval()
    late = LATE if b == "sfcn" else LATE / "dense_late"
    recipe = late / f"{task}_clinical.joblib"
    key = str(recipe) if b == "sfcn" else recipe.name
    assert sha(recipe) == json.loads((late / "lock.json").read_text())[key]
    stack = joblib.load(recipe)["stack"]
    assert np.array_equal(stack.classes_, np.arange(len(classes)))
    heads = {}
    for name in ["C1", "C7"]:
        fn = PRIOR / b / task / a / f"{name}.pt"
        assert sha(fn) == json.loads((PRIOR / "lock.json").read_text())[str(fn)]
        s = load(fn)
        head = DropHead(len(classes), s["config"])
        head.load_state_dict(s["head"])
        heads[name] = head.to(device).eval()
    return model, orig, stack, heads


def stack_logits(stack: LogisticRegression, vl: torch.Tensor, cl: torch.Tensor) -> torch.Tensor:
    """Apply the fitted stack to log probabilities, adding a zero reference logit for binary tasks."""
    z = torch.cat([x.softmax(-1).clamp(1e-7, 1).log() for x in (vl, cl)], -1).double()
    score = z @ torch.as_tensor(stack.coef_.T, device=z.device) + torch.as_tensor(
        stack.intercept_, device=z.device
    )
    return torch.cat([torch.zeros_like(score), score], -1) if score.size(-1) == 1 else score


def coalition_values(
    model: torch.nn.Module,
    orig: torch.nn.Module,
    stack: LogisticRegression,
    heads: dict[str, DropHead],
    va: torch.Tensor,
    vo: torch.Tensor,
    ra: torch.Tensor,
    ro: torch.Tensor,
    x: torch.Tensor,
    bits: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Return class scores by visit, input subset and class for each prediction method."""
    n = len(x)

    def feats(
        net: torch.nn.Module, v: torch.Tensor, r: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pair each clinical subset with the reference MRI first and the observed MRI second."""
        med = net.clinical.encoder.median
        fields = torch.where(bits[None], x[:, None, :], med)
        c = net.clinical.encoder(fields.flatten(0, 1)).reshape(n, 128, -1)
        c = c.repeat(1, 2, 1).reshape(n * 256, -1)
        vis = torch.stack([r.expand_as(v), v], 1).repeat_interleave(128, dim=1).reshape(n * 256, -1)
        return vis, c, net.vision.head(vis), net.clinical.head(c)

    v, c, vl, cl = feats(orig, vo, ro)
    assert torch.equal(model.clinical.encoder.median, orig.clinical.encoder.median)
    z = {
        "intermediate": model.head(*feats(model, va, ra)),
        "stack": stack_logits(stack, vl, cl),
        "clinical": cl,
        "vision": vl,
    }
    z.update({k: h(v, c, vl, cl) for k, h in heads.items()})
    return {k: t.reshape(n, 256, -1).cpu().numpy().astype(float) for k, t in z.items()}


@torch.no_grad()
def run(b: str, classes: Sequence[str]) -> None:
    """Verify complete-input predictions and save exact input contributions for each cohort."""
    task = "_".join(classes)
    a = leader(b, task)
    model, orig, stack, heads = branches(b, classes, a)
    ref = torch.tensor(read(OUT / "reference.nii.gz")[None, None], device="cuda")
    ra, ro = [m.vision.encoder(ref) for m in [model, orig]]
    bits, mat = design()
    pieces = []
    for cohort in ["ADNI", "OASIS3", "MIRIAD"]:
        if cohort == "MIRIAD" and task != "CN_Dementia":
            continue
        feat = load(MODELS / "features" / cohort / (task + ".pt"))
        z = load(PRIOR / "evaluation_cache" / cohort / (task + ".pt"))
        assert feat["session"] == z["session"]
        maps = feat[b].cuda()
        va = torch.cat(
            [model.vision.encoder.projection(describe(model.vision, b, m)) for m in maps.split(32)]
        )
        vo = z["xs"][0 if b == "sfcn" else 4].cuda()
        x = feat["x"].cuda()
        label = cohort if cohort != "MIRIAD" else "MIRIAD_longitudinal"
        prefix = f"{label}-{task}-{b}-{a}"
        pred = np.load(MODELS / "predictions" / (prefix + ".npz"))
        assert np.array_equal(pred["session"], z["session"])
        dp = np.load(PRIOR / "predictions" / (prefix + ".npz"))
        tab = (
            pd.read_csv(
                LATE
                / "dense_late"
                / label.replace("_longitudinal", "/longitudinal")
                / (task + ".csv")
            )
            .set_index("session")
            .loc[z["session"]]
        )

        def columns(key: str, tab: pd.DataFrame = tab) -> np.ndarray:
            """Read saved probabilities in the task's class order."""
            return tab[[key + "__" + k for k in classes]].values

        saved = {
            "intermediate": pred["p"],
            "stack": columns(("dense_" if b == "dense" else "") + "clinical_stack"),
            "vision": columns("dense" if b == "dense" else "vision"),
            "clinical": columns("clinical"),
            "C1": dp["C1_both"],
            "C7": dp["C7_both"],
        }
        for j in range(0, len(x), 24):
            sl = slice(j, j + 24)
            vals = coalition_values(model, orig, stack, heads, va[sl], vo[sl], ra, ro, x[sl], bits)
            for method, logits in vals.items():
                p = torch.tensor(logits[:, -1]).softmax(1).numpy()
                np.testing.assert_allclose(p, saved[method][sl], atol=0.001)
                for lo, hi in [(0, 2), (0, 1), (1, 2)] if len(classes) == 3 else [(0, 1)]:
                    margin = logits[:, :, hi] - logits[:, :, lo]
                    phi = margin @ mat.T
                    np.testing.assert_allclose(phi.sum(1), margin[:, -1] - margin[:, 0], atol=1e-9)
                    inter = margin[:, 255] - margin[:, 127] - margin[:, 128] + margin[:, 0]
                    if method in ("stack", "clinical", "vision"):
                        assert abs(inter).max() < 2e-5
                    missing = np.isnan(x[sl].cpu().numpy())
                    assert np.max(np.abs(phi[:, 1:][missing]), initial=0) < 1e-4
                    row = pd.DataFrame(phi, columns=PLAYERS)
                    row["subject_id"] = z["ids"][sl]
                    row["session"] = z["session"][sl]
                    row["baseline"] = z["baseline"][sl]
                    row["group"] = np.array(classes)[z["y"][sl].numpy()]
                    row["margin"] = margin[:, -1]
                    row["reference"] = margin[:, 0]
                    row["interaction"] = inter
                    row["image_effect"] = margin[:, 255] - margin[:, 127]
                    row["clinical_effect"] = margin[:, 255] - margin[:, 128]
                    row["mri_group"] = margin[:, 128] - margin[:, 0] + inter / 2
                    row["clinical_group"] = margin[:, 127] - margin[:, 0] + inter / 2
                    np.testing.assert_allclose(
                        row.mri_group + row.clinical_group, row.margin - row.reference, atol=1e-8
                    )
                    pieces.append(
                        row.assign(
                            cohort=cohort,
                            task=task,
                            arch=a,
                            method=method,
                            contrast=classes[hi] + "-" + classes[lo],
                            backbone=b,
                        )
                    )
        print(task, b, cohort, len(x), "verified", flush=True)
    path = OUT / "coalitions" / f"{b}_{task}.csv"
    pd.concat(pieces).to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    (OUT / "coalitions").mkdir(exist_ok=True)
    for classes in TASKS:
        for b in ["dense", "sfcn"]:
            if not (OUT / "coalitions" / (b + "_" + "_".join(classes) + ".csv")).exists():
                run(b, classes)
