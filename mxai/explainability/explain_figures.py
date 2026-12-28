"""Group summaries only. Plots never contain native participant images."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from mxai.explainability.explain_setup import DATA_DIR, OUT, read

FIG = Path("Manuscript/build")
COH = ["ADNI", "OASIS3", "MIRIAD"]
COLORS = {"dense": "#056969", "sfcn": "#bf502e"}
MODELS = {"dense": "DenseNet-121", "sfcn": "SFCN"}
DARK = "#172e40"
TRI = "CN_MCI_Dementia"
BIN = "CN_Dementia"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "pdf.fonttype": 42,
    }
)


def save(fig: Figure, name: str) -> None:
    """Write matching PDF and PNG figures and release the plotting canvas."""
    for suffix in (".pdf", ".png"):
        fig.savefig(FIG / (name + suffix), dpi=180, facecolor="white")
    plt.close(fig)


def modality() -> None:
    """Plot MRI attribution shares and their range across individual reference scans."""
    fig, axes = plt.subplots(2, 1, figsize=(5.25, 5.35))
    fig.subplots_adjust(left=0.35, right=0.95, bottom=0.10, top=0.85, hspace=0.60)
    data = pd.read_csv(OUT / "reference_sensitivity.csv")
    v = (
        data[data.task == TRI]
        .set_index(["cohort", "backbone", "method", "reference"])
        .share.sort_index()
    )
    for ax, cohort in zip(axes, COH[:2]):
        ax.set_title("ADNI test" if cohort == "ADNI" else "OASIS-3", loc="left", weight="bold")
        for i, method in enumerate(["intermediate", "stack", "C1", "C7"]):
            for b, delta in [("dense", -0.18), ("sfcn", 0.18)]:
                f = v.loc[(cohort, b, method)] * 100
                y = i + delta
                ax.plot([f.loc[1:].min(), f.loc[1:].max()], [y, y], color=COLORS[b], lw=2)
                ax.plot(f.loc[0], y, "o" if b == "dense" else "s", color=COLORS[b], ms=5)
                ax.text(
                    max(f.max(), f.loc[0]) + 1.6,
                    y,
                    f"{f.loc[0]:.1f}%",
                    va="center",
                    fontsize=9,
                    color=COLORS[b],
                    weight="bold",
                )
        ax.set(xlim=(0, 62), ylim=(3.5, -0.55))
        ax.set_yticks(
            range(4),
            ["Residual fusion", "Logistic stacking", "Frozen, no dropout", "Frozen, dropout"],
            fontsize=10,
        )
        ax.set_xticks(range(0, 51, 10), [f"{i}%" for i in range(0, 51, 10)], fontsize=9)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="x", color="#dce4e8")
        ax.set_axisbelow(True)
    fig.legend(
        handles=[
            Line2D([], [], marker=m, color=COLORS[b], label=MODELS[b], ls="")
            for b, m in [("dense", "o"), ("sfcn", "s")]
        ],
        loc="upper center",
        frameon=False,
        ncol=2,
    )
    axes[-1].set_xlabel("MRI attribution share", color=DARK)
    save(fig, "xai_modality")


def maps() -> None:
    """Render spatial summaries from the stored group measurements."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    template = nib.load(DATA_DIR / "mni152.nii.gz")
    roi = nib.load(OUT / "atlas.nii.gz")
    vol = resample_from_to(template, roi, order=1).get_fdata().transpose(2, 1, 0)
    labels = read(OUT / "atlas.nii.gz")
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.85))
    fig.subplots_adjust(
        left=0.142, right=0.985, top=0.845, bottom=0.132, hspace=0.025, wspace=0.035
    )
    fig.text(0.032, 0.94, "Repeat scans and model controls", fontsize=17, weight="bold")
    fig.text(
        0.032,
        0.895,
        "CN versus dementia   /   median within-brain saliency percentile   /   coronal template plane near y = −22 mm",
        fontsize=10,
    )
    for j, b in enumerate(["dense", "sfcn"]):
        for k, cohort in enumerate(COH):
            col = 3 * j + k
            stacks = {m: [] for m in ["ig", "alt_ig", "input", "randomized"]}
            for path in sorted((OUT / "spatial" / b / BIN).glob("*.npz")):
                with np.load(path) as z:
                    if str(z["cohort"]) != cohort:
                        continue
                    mask = z["brain_mask"]
                    for name, values in stacks.items():
                        a = np.full(mask.shape, np.nan)
                        a[mask] = rankdata(z[name][mask]) / mask.sum()
                        values.append(a)
            assert len(stacks["ig"]) == 16
            for i, name in enumerate(stacks):
                a = np.median(stacks[name], axis=0).reshape(32, 32, 32)
                ax = axes[i, col]
                ax.imshow(vol[:, 60, :], origin="lower", cmap="gray", vmin=0, vmax=90)
                overlay = np.ma.masked_invalid(a[:, 15, :])
                im = ax.imshow(
                    overlay,
                    origin="lower",
                    extent=[-0.5, 127.5, -0.5, 127.5],
                    cmap="magma",
                    vmin=0.25,
                    vmax=0.85,
                    alpha=0.82,
                    interpolation="nearest",
                )
                ax.contour(labels[:, 60, :] == 1, levels=[0.5], colors="#61f2ed", linewidths=0.85)
                ax.set_xticks([])
                ax.set_yticks([])
                if not i:
                    ax.set_title(
                        MODELS[b] + "\n" + cohort.replace("OASIS3", "OASIS-3"),
                        fontsize=9,
                        weight="bold",
                        color=COLORS[b],
                    )
                if not col:
                    ax.set_ylabel(
                        [
                            "Integrated\ngradients",
                            "Repeat scan\nintegrated gradients",
                            "Gradient ×\ndifference",
                            "Randomized weights\ngradient × difference",
                        ][i],
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=10,
                        fontsize=9,
                    )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.16, 0.082, 0.27, 0.011]),
        orientation="horizontal",
        ticks=[0.25, 0.5, 0.75, 0.85],
    )
    bar.ax.tick_params(labelsize=8)
    fig.text(
        0.455,
        0.072,
        "Cyan contours mark the atlas hippocampi. Each panel summarizes 16 participants.",
        fontsize=9,
    )
    fig.text(
        0.03,
        0.018,
        "Absolute attributions are pooled within 4 × 4 × 4 voxel blocks. The lower two rows test sensitivity to resetting the fusion head, MRI projection and final MRI blocks.",
        fontsize=8.4,
    )
    save(fig, "xai_maps")


if __name__ == "__main__":
    modality()
    maps()
