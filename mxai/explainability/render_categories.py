"""Render aligned cohort panels after independent session and input checks."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle

from mxai.explainability.category_models import WIN
from mxai.explainability.explain_panels import (
    SELECTED,
    A,
    C,
    H,
    cases,
    labels,
    to_grid,
    vision_choice,
)
from mxai.explainability.explain_setup import OUT, REV, frame, read
from mxai.explainability.revision_plots import (
    bars,
    bundle,
    green,
    ink,
    out,
    red,
    save,
    scans,
    suffix,
)
from mxai.intermediate.intermediate_train import FEATURES, PRIOR
from mxai.intermediate.intermediate_train import OUT as MODELS

COHORTS = ["ADNI", "OASIS3", "MIRIAD"]
titles = ["Vision only", "Feature concatenation", "Bidirectional cross-attention"]


def verified_data() -> dict[tuple[str, str], tuple[np.ndarray, list[dict[str, np.ndarray]]]]:
    """Verify session hashes and probabilities for all three models before exporting the alignment audit."""
    src = frame()
    data = {}
    checks = []
    for h in COHORTS:
        cls = labels(h)
        t = "_".join(cls)
        selected = cases(h)
        assert selected.subject_id.nunique() == len(cls)
        df = pd.read_csv(REV / "fusion_study" / h / (t + ".csv")).set_index("session")
        best, scores = vision_choice(h)
        for label, s in selected.iterrows():
            sid = s.session
            assert (
                df.loc[sid, "Group"] == label and src.loc[sid, "processed_path"] == s.processed_path
            )
            image = read(s.processed_path)
            c = src.loc[sid, FEATURES].to_numpy("float32")
            rows = []
            deltas = {}
            for arch in A:
                r = dict(np.load(SELECTED / f"{h}_{arch}_{label}.npz"))
                assert r["session"] == sid
                # Matching diagnoses alone cannot guarantee that the same session was plotted.
                assert r["image_hash"] == hashlib.sha256(image.tobytes()).hexdigest()
                assert r["clinical_hash"] == hashlib.sha256(c.tobytes()).hexdigest()
                sel = WIN.loc[t, arch]
                assert str(r["schedule"]) == sel.schedule
                if arch == "vision":
                    assert str(r["backbone"]) == best
                    col = "vision" if best == "sfcn" else "dense"
                    p = df.loc[sid, [col + "__" + v for v in cls]].to_numpy("float64")
                else:
                    assert str(r["backbone"]) == sel.backbone
                    folder = MODELS if sel.schedule == "adapted" else PRIOR
                    keys = np.load(folder / "predictions" / f"{h}-{t}-{sel.backbone}-{arch}.npz")
                    col = "p" if sel.schedule == "adapted" else sel.schedule + "_both"
                    p = keys[col][keys["session"] == sid][0]
                # Report actual drift from the mixed-precision evaluation, including the CPU reruns.
                delta = float(abs(p - r["p"]).max())
                deltas[arch + "_max_probability_delta"] = delta
                tolerance = 0.015 if h == "ADNI" and label != "CN" else 0.001
                assert p.argmax() == r["p"].argmax() and delta < tolerance, (
                    h,
                    label,
                    arch,
                    p,
                    r["p"],
                )
                assert all(np.isfinite(r[k]).all() and np.ptp(r[k]) > 0 for k in ["grad", "score"])
                rows.append(r)
            data[h, label] = image, rows
            checks.append(
                dict(
                    cohort=h,
                    task=t,
                    reference=label,
                    vision_model=best,
                    dense_auc=scores["dense"],
                    sfcn_auc=scores["sfcn"],
                    **deltas,
                    same_mri_and_session=True,
                    same_fusion_clinical_data=True,
                    **{a: cls[z["p"].argmax()] for a, z in zip(A, rows)},
                )
            )
    audit = pd.DataFrame(checks)
    print(audit.to_string(index=False), flush=True)
    audit.to_csv(OUT / "validation/aggregates/figure_alignment.csv", index=False)
    return data


def aligned(
    data: dict[tuple[str, str], tuple[np.ndarray, list[dict[str, np.ndarray]]]], i: int, kind: str
) -> None:
    """Plot one model and saliency method using the same six axial levels for every session."""
    aff = nib.load(OUT / "atlas.nii.gz").affine
    zs = np.rint((np.arange(-24, 47, 14) - aff[2, 3]) / aff[2, 2]).astype(int)
    fig = plt.figure(figsize=(13, 15))
    method = "Grad-CAM++" if kind == "grad" else "Score-CAM"
    fig.text(0.02, 0.966, titles[i], va="center", fontsize=23, weight="bold")
    fig.text(0.98, 0.966, method, ha="right", va="center", fontsize=19, color=ink)
    left = 0.159
    width = 0.823 / 6
    for j, z in enumerate(zs):
        fig.text(
            left + width * (j + 0.5),
            0.93,
            f"z = {aff[2, 2] * z + aff[2, 3]:.0f} mm",
            ha="center",
            fontsize=13,
        )
    top = 0.922
    for h in COHORTS:
        cls = labels(h)
        sample = data[h, cls[0]][1][i]
        bb = "SFCN" if sample["backbone"] == "sfcn" else "DenseNet-121"
        detail = "Three classes" if h != "MIRIAD" else "CN vs dementia"
        fig.add_artist(
            Rectangle(
                (0.018, top - 0.029), 0.964, 0.029, color="#e5edf2", lw=0, transform=fig.transFigure
            )
        )
        fig.text(
            0.026,
            top - 0.0145,
            h.replace("OASIS3", "OASIS-3"),
            weight="bold",
            fontsize=15,
            va="center",
        )
        fig.text(0.163, top - 0.0145, detail, fontsize=14, va="center")
        fig.text(0.971, top - 0.0145, bb, fontsize=14, va="center", ha="right", weight="bold")
        top -= 0.033
        for label in cls:
            img, rows = data[h, label]
            r = rows[i]
            y = top - 0.089
            target = cls[r["p"].argmax()]
            color = green if target == label else red
            fig.text(0.025, y + 0.067, label, fontsize=14.5, weight="bold")
            fig.text(0.025, y + 0.044, "Predicted", fontsize=11)
            fig.text(0.025, y + 0.028, target, fontsize=14, color=color, weight="bold")
            fig.text(
                0.025,
                y + 0.010,
                ">99.9%" if r["p"].max() > 0.999 else f"{r['p'].max():.1%}",
                fontsize=13,
                color=color,
            )
            heat = to_grid(torch.tensor(r[kind])[None, None], str(r["backbone"]) == "sfcn")[
                0, 0
            ].numpy()
            heat = (heat - heat.min()) / np.ptp(heat)
            vmax = np.percentile(img, 99.95)
            for j, z in enumerate(zs):
                ax = fig.add_axes([left + j * width, y, width - 0.002, 0.089])
                ax.imshow(img[z], origin="lower", cmap="gray", vmin=0, vmax=vmax, aspect="auto")
                ax.imshow(
                    heat[z], origin="lower", cmap="jet", alpha=0.45, vmin=0, vmax=1, aspect="auto"
                )
                ax.set_axis_off()
            if target != label:
                fig.add_artist(
                    Rectangle(
                        (left - 0.001, y - 0.001),
                        0.823,
                        0.091,
                        fill=False,
                        lw=2,
                        ec=red,
                        transform=fig.transFigure,
                    )
                )
            top = y - 0.004
        top -= 0.005
    fig.text(0.02, 0.037, "Rows show reference diagnoses. Red outlines mark errors.", fontsize=12)
    fig.text(0.02, 0.017, "The same scans and slices appear across all three models.", fontsize=12)
    cb = fig.add_axes([0.665, 0.031, 0.314, 0.012])
    fig.colorbar(
        mpl.cm.ScalarMappable(cmap="jet"), cax=cb, orientation="horizontal", ticks=[0, 0.5, 1]
    )
    cb.set_title("Relative activation within scan", fontsize=12)
    save(fig, ("gradcampp_grid" if kind == "grad" else "scorecam_grid") + suffix[i])


def render() -> None:
    """Verify the shared inputs, render MRI and clinical panels and assemble the figure archive."""
    data = verified_data()
    for i in range(3):
        for kind in ["grad", "score"]:
            aligned(data, i, kind)
        for h, tag, co in zip(H, ["", "_oasis3"], ["ADNI", "OASIS-3"]):
            images = [data[h, c][0] for c in C]
            rows = [data[h, c][1][i] for c in C]
            if i:
                bars(rows, i, co, tag)
            if h == "ADNI" and i == 0:
                scans(images, rows, i, co, tag, "raw")
            if h == "OASIS3":
                for kind in ["grad", "score"]:
                    scans(images, rows, i, co, tag, kind)
    bundle()
    for f in out.iterdir():
        if f.suffix in [".png", ".pdf", ".csv"]:
            shutil.copyfile(f, Path("Manuscript/figures_revision") / f.name)
    for suffix0 in ["pdf", "png"]:
        for base in [Path("figures"), Path("Manuscript/build"), Path("/mnt/data")]:
            if base.exists():
                shutil.copyfile(
                    out / ("gradcampp_grid." + suffix0), base / ("fig5_vision." + suffix0)
                )


if __name__ == "__main__":
    render()
