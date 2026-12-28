"""Publication figures drawn only from frozen evaluation outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from nibabel.processing import resample_from_to
from scipy.stats import rankdata

import mxai.explainability.explain_figures as base
from mxai.explainability.explain_analysis import FEATURES, KEY, PUB, ROOT
from mxai.explainability.explain_figures import (
    BIN,
    COH,
    COLORS,
    DARK,
    MODELS,
    TRI,
    modality,
    save,
)
from mxai.explainability.explain_setup import DATA_DIR, NAMES, OUT, read

FIGDIR = Path("Manuscript/figures_revision/validation")
FIGDIR.mkdir(exist_ok=True, parents=True)
base.FIG = FIGDIR


def get(n: str) -> pd.DataFrame:
    """Read a named aggregate CSV from the validation output directory."""
    return pd.read_csv(PUB / (n + ".csv"))


def row(t: str, c: str) -> str:
    """Format the task and cohort for a plot row."""
    return ("Binary" if t == BIN else "Three-class") + "   /   " + c.replace("OASIS3", "OASIS-3")


pairs = [(BIN, c) for c in COH] + [(TRI, c) for c in COH[:2]]


def title(f: Figure, a: str, b: str) -> None:
    """Place a heading and subtitle in figure coordinates."""
    f.text(0.035, 0.935, a, weight="bold", fontsize=17)
    f.text(0.035, 0.87, b, fontsize=10)


def forest(
    src: str,
    items: list[tuple[str, str, tuple[float, float]]],
    name: str,
    heading: str,
    sub: str,
    foot: str,
) -> None:
    """Plot paired backbone estimates and intervals for each requested metric and axis range."""
    if name == "xai_perturb":
        f, axes = plt.subplots(1, len(items), figsize=(9, 6.2))
        f.subplots_adjust(left=0.21, right=0.976, bottom=0.20, top=0.746, wspace=0.22)
        f.text(0.03, 0.92, heading, fontsize=18, weight="bold")
        d = get(src).set_index(KEY + ["metric"])
        for j, (key, label, lim) in enumerate(items):
            ax = axes[j]
            ax.set_title(label, color=DARK, fontsize=14, loc="left", weight="bold", pad=12)
            for i, (t, c) in enumerate(pairs):
                if i % 2 == 0:
                    ax.axhspan(i - 0.5, i + 0.5, color="#f1f5f6", zorder=-2)
                for b, delta in [("dense", -0.13), ("sfcn", 0.13)]:
                    if (b, t, c, key) not in d.index:
                        continue
                    z = d.loc[b, t, c, key]
                    y = i + delta
                    ax.plot([z.low, z.high], [y, y], lw=1.65, c=COLORS[b])
                    ax.scatter(
                        z.estimate, y, s=36, color=COLORS[b], edgecolors="white", lw=0.6, zorder=3
                    )
            ax.set_yticks(
                range(5), [row(*v).replace("   /   ", "\n") for v in pairs] if not j else [""] * 5
            )
            ax.tick_params(length=0, pad=6, labelsize=13)
            ax.set_ylim(4.5, -0.5)
            if lim is None or lim[0] <= 0:
                ax.axvline(0, color="#8d9da9", ls="--", lw=0.8)
            if lim is not None:
                ax.set_xlim(*lim)
            if j < 2:
                ax.set_xticks([-0.5, 0, 0.5, 1])
            else:
                ax.locator_params(axis="x", nbins=3)
        f.legend(
            handles=[
                Line2D([0], [0], marker="o", color=COLORS[b], label=v, ls="")
                for b, v in MODELS.items()
            ],
            loc="lower left",
            fontsize=13,
            bbox_to_anchor=(0.01, 0.02),
            frameon=False,
            ncol=2,
            columnspacing=1,
            handletextpad=0.25,
        )
        f.text(0.45, 0.06, "Participant medians and 95% bootstrap intervals", fontsize=13)
        save(f, name)
        return
    f, axes = plt.subplots(1, len(items), figsize=(12, 5.8))
    f.subplots_adjust(left=0.195, right=0.976, bottom=0.20, top=0.746, wspace=0.22)
    title(f, heading, sub)
    d = get(src).set_index(KEY + ["metric"])
    for j, (key, label, lim) in enumerate(items):
        ax = axes[j]
        ax.set_title(label, color=DARK, fontsize=11, loc="left", weight="bold", pad=12)
        for i, (t, c) in enumerate(pairs):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f1f5f6", zorder=-2)
            for b, delta in [("dense", -0.13), ("sfcn", 0.13)]:
                if (b, t, c, key) not in d.index:
                    continue
                z = d.loc[b, t, c, key]
                y = i + delta
                ax.plot([z.low, z.high], [y, y], lw=1.65, c=COLORS[b])
                ax.scatter(
                    z.estimate, y, s=36, color=COLORS[b], edgecolors="white", lw=0.6, zorder=3
                )
        ax.set_yticks(range(5), [row(*v) for v in pairs] if not j else [""] * 5)
        ax.tick_params(length=0, pad=6, labelsize=9.5)
        ax.set_ylim(4.5, -0.5)
        if lim is None or lim[0] <= 0:
            ax.axvline(0, color="#8d9da9", ls="--", lw=0.8)
        if lim is not None:
            ax.set_xlim(*lim)
        ax.locator_params(axis="x", nbins=5)
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", color=COLORS[b], label=v, ls="") for b, v in MODELS.items()
        ],
        loc="lower left",
        bbox_to_anchor=(0.018, 0.041),
        frameon=False,
        ncol=2,
        columnspacing=1,
        handletextpad=0.25,
    )
    f.text(0.285, 0.07, foot, fontsize=9)
    save(f, name)


def cascade() -> None:
    """Show how map similarity changes as successive model components are reset."""
    d = get("pilot")
    f, aa = plt.subplots(1, 2, figsize=(11, 5.6))
    f.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.75, wspace=0.17)
    title(
        f,
        "How much of the map survives parameter resets?",
        "Similarity to the trained gradient × MRI difference map after each cumulative reset. The clinical encoder remains fixed.",
    )
    for ax, b in zip(aa, MODELS):
        for i, (t, c) in enumerate(pairs):
            z = d[
                (d.task == t)
                & (d.cohort == c)
                & (d.backbone == b)
                & d.metric.str.startswith("stage")
            ].sort_values("metric")
            ax.plot(
                np.arange(4),
                z.estimate,
                marker=["o", "s", "^"][i % 3],
                color=["#295891", "#b55532", "#007b6e"][i % 3],
                ls="-" if i < 3 else "--",
                ms=5,
                lw=1.7,
                label=row(t, c),
            )
        ax.set_xticks(
            range(4),
            ["Fusion\nhead", "MRI\nprojection", "Final MRI\nblocks", "Remaining\nMRI layers"],
            fontsize=9,
        )
        ax.set_title(MODELS[b], loc="left", color=DARK, weight="bold", fontsize=12)
        ax.set_ylim(-0.1, 1)
        ax.tick_params(length=0)
        ax.grid(axis="y", color="#dde5e7")
    aa[0].set_ylabel("Median spatial Spearman correlation")
    f.legend(
        *aa[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.025),
        columnspacing=1.2,
    )
    save(f, "xai_randomization")


def heat() -> None:
    """Compare regional attribution profiles across cohorts."""
    d = get("profiles")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8))
    fig.subplots_adjust(left=0.164, right=0.98, bottom=0.237, top=0.756, wspace=0.12)
    title(
        fig,
        "Regional attribution profiles",
        "Mean activation × gradient magnitude per voxel relative to the mean of 14 regions. Diagnoses receive equal weight.",
    )
    for ax, b in zip(axes, MODELS):
        a = (
            d[(d.backbone == b) & (d.metric == "cam")]
            .set_index(["task", "cohort"])
            .loc[pairs, NAMES]
            .values.T
        )
        m = ax.imshow(a, aspect="auto", cmap="BrBG", vmin=0, vmax=2)
        ax.set_xticks(range(5), ["ADNI", "OASIS-3", "MIRIAD", "ADNI", "OASIS-3"], fontsize=9)
        ax.set_yticks(range(14), NAMES if b == "dense" else [""] * 14, fontsize=9)
        ax.tick_params(length=0)
        ax.axvline(2.5, color="white", lw=3)
        ax.set_title(MODELS[b], loc="left", weight="bold", color=DARK)
        for (i, j), v in np.ndenumerate(a):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > 1.65 or v < 0.35 else DARK,
            )
        ax.text(
            0.3,
            -0.125,
            "CN vs dementia",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
            weight="bold",
        )
        ax.text(
            0.8,
            -0.125,
            "Three-class",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
            weight="bold",
        )
    fig.colorbar(
        m, cax=fig.add_axes([0.29, 0.092, 0.48, 0.019]), orientation="horizontal", extend="max"
    )
    save(fig, "xai_profiles")


def interaction() -> None:
    """Plot changes in regional blur sensitivity after masking clinical features."""
    d = get("interaction_matrix")
    f, aa = plt.subplots(2, 2, figsize=(9, 10))
    f.subplots_adjust(left=0.235, right=0.98, bottom=0.21, top=0.93, hspace=0.48, wspace=0.08)
    from matplotlib.colors import SymLogNorm

    mx = d[d.feature != "all"][NAMES].max().max()
    for i, b in enumerate(MODELS):
        for j, c in enumerate(COH[:2]):
            ax = aa[i, j]
            x = (
                d[(d.backbone == b) & (d.cohort == c) & (d.task == TRI)]
                .set_index("feature")
                .reindex(FEATURES)[NAMES]
                .values
            )
            m = ax.imshow(
                x.T,
                aspect="auto",
                cmap="viridis",
                norm=SymLogNorm(linthresh=0.0001, vmin=0, vmax=mx),
            )
            ax.set_xticks(
                range(7),
                ["Age", "Education", "APOE ε4", "Female", "MMSE", "Digit Symbol", "Trail Making B"],
                ha="right",
                rotation=50,
                fontsize=13,
            )
            ax.set_yticks(range(14), NAMES if not j else [""] * 14, fontsize=13)
            ax.tick_params(length=0)
            ax.set_title(
                MODELS[b] + "  /  " + c.replace("OASIS3", "OASIS-3"),
                fontsize=15,
                weight="bold",
                pad=10,
            )
    cb = f.colorbar(m, cax=f.add_axes([0.235, 0.079, 0.71, 0.018]), orientation="horizontal")
    cb.ax.tick_params(labelsize=13)
    cb.set_label("Absolute logit difference", fontsize=14)
    save(f, "xai_interactions")


def saliency() -> None:
    """Overlay group attribution percentiles on the common MRI template."""
    template = nib.load(DATA_DIR / "mni152.nii.gz")
    roi = nib.load(OUT / "atlas.nii.gz")
    vol = resample_from_to(template, roi, order=1).get_fdata().transpose(2, 1, 0)
    labels = read(OUT / "atlas.nii.gz")
    fig, aa = plt.subplots(5, 6, figsize=(10, 8.5))
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.125, top=0.865, hspace=0.03, wspace=0.03)
    for xpos, label in [(0.388, "DenseNet-121"), (0.79, "SFCN")]:
        fig.text(xpos, 0.95, label, ha="center", fontsize=18, weight="bold")
    for j, b in enumerate(MODELS):
        data = {co: [[] for _ in range(5)] for co in COH}
        cams = {}
        for p in (ROOT / "full" / b / BIN).glob("*.npz"):
            with np.load(p) as z:
                if "cam_map" in z:
                    cams[z["session"].item()] = z["cam_map"]
        for p in sorted((ROOT / "precision" / b / BIN).glob("*.npz")):
            z = dict(np.load(OUT / "spatial" / b / BIN / p.name))
            a = dict(np.load(p))
            mask = z["brain_mask"]
            for idx, arr in enumerate(
                [cams[z["session"].item()], a["ig"], a["alt_ig"], z["input"], a["random_map"]]
            ):
                v = np.zeros_like(arr)
                v[mask] = rankdata(arr[mask]) / sum(mask)
                data[str(z["cohort"])][idx].append(v.reshape(32, 32, 32))
        for k, c in enumerate(COH):
            for i, maps in enumerate(data[c]):
                assert len(maps) == 16
                ax = aa[i, j * 3 + k]
                # Select pooled block containing y index 60. Template overlay uses matching coordinates.
                a = np.median(maps, 0)[:, 15, :]
                ax.imshow(vol[:, 60, :], origin="lower", cmap="gray", vmin=0, vmax=90)
                ax.imshow(
                    a,
                    origin="lower",
                    extent=[-0.5, 127.5, -0.5, 127.5],
                    interpolation="nearest",
                    cmap="jet",
                    vmin=0,
                    vmax=1,
                    alpha=0.45,
                )
                ax.contour(
                    (labels[:, 60, :] == 1).astype(float),
                    levels=[0.5],
                    colors="white",
                    linewidths=0.65,
                )
                ax.set_axis_off()
                if not i:
                    ax.set_title(
                        c.replace("OASIS3", "OASIS-3"), fontsize=14, color=DARK, weight="bold"
                    )
                if not j and not k:
                    ax.text(
                        -0.07,
                        0.5,
                        [
                            "Activation ×\ngradient",
                            "IG, 64 steps",
                            "Repeat IG",
                            "Input\ngradient ×\ndifference",
                            "After all\nMRI resets",
                        ][i],
                        ha="right",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=15,
                    )
    fig.colorbar(
        plt.cm.ScalarMappable(cmap="jet"),
        cax=fig.add_axes([0.21, 0.07, 0.3, 0.018]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    ).ax.tick_params(labelsize=15)
    fig.text(0.55, 0.07, "Median saliency percentile", fontsize=15)
    save(fig, "xai_validation_maps")


if __name__ == "__main__":
    if "full" not in sys.argv:
        modality()
        cascade()
        forest(
            "pilot",
            [
                ("C1", "No dropout", (0.80, 1.008)),
                ("C7", "Trained with dropout", (0.80, 1.008)),
                ("retention", "Paired change", (-0.04, 0.01)),
            ],
            "xai_mask",
            "Spatial stability when clinical data are hidden",
            "Within-scan rank correlation between MRI maps with complete and MRI-only inputs. Positive change favors dropout.",
            "Participant medians and 95% bootstrap intervals. The two heads share frozen encoders.",
        )
    if "pilot" not in sys.argv:
        forest(
            "full",
            [
                ("blur_cam", "Activation ×\ngradient", (-0.65, 1)),
                ("blur_input", "Gradient ×\ndifference", (-0.65, 1)),
                ("hippo", "Hippocampus −\ncontrols (logits)", None),
            ],
            "xai_perturb",
            "Regional sensitivity to blur",
            "Adjusted rank correlations across 14 regions (left and middle) and absolute margin change relative to matched regions (right).",
            "Participant medians and 95% bootstrap intervals. The right panel uses logit units.",
        )
        heat()
        interaction()
        saliency()
