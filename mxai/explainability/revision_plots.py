"""Rebuild manuscript panels after run_explain.sh panels and tabplots."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from mxai.explainability.explain_panels import C, D, H, cases, to_grid
from mxai.explainability.explain_setup import OUT, REV, read

mpl.use("Agg")
import re
import subprocess

import matplotlib.pyplot as plt
import nibabel as nib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

out = Path("figures/revision")
out.mkdir(exist_ok=True, parents=True)
ink, blue, red, green = "#162d45", "#236cb3", "#bf3b44", "#007c76"
colors = [blue, green, "#bd5c2b"]
mpl.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a8b7c6",
        "xtick.color": ink,
        "ytick.color": ink,
        "pdf.fonttype": 42,
    }
)
names = ["Age", "Education", "APOE ε4", "Female", "MMSE", "Digit Symbol", "Trail Making B"]
model = ["Vision only", "Feature concatenation", "Bidirectional cross-attention"]
suffix = ["", "_multimodal_concat", "_multimodal_cross_attn"]


def save(fig: Figure, name: str) -> None:
    """Write matching PDF and PNG figures and release the plotting canvas."""
    for ext in ["pdf", "png"]:
        fig.savefig(out / (name + "." + ext), dpi=240, facecolor="white")
    plt.close(fig)


def head(fig: Figure, title: str, sub: str) -> None:
    """Place the title and explanatory line above the plot area."""
    fig.text(0.035, 0.94, title, weight="bold", fontsize=16, va="center")
    fig.text(0.035, 0.874, sub, fontsize=10.5, va="center")


def demog() -> None:
    """Summarize ADNI demographics using one record per participant."""
    d = pd.read_csv(REV / "foundation" / "manifest.csv")
    d = d[d.cohort == "ADNI"].sort_values(["AGE", "session"]).drop_duplicates("subject_id")
    for sex in [False, True]:
        fig, (l, r) = plt.subplots(1, 2, figsize=(11, 5.1))
        fig.subplots_adjust(top=0.74, left=0.075, bottom=0.15, right=0.97, wspace=0.27)
        head(
            fig,
            "ADNI   /   " + ("Sex" if sex else "Age") + " distribution",
            f"{len(d)} participants   •   One observation per participant at youngest recorded age   •   All splits",
        )
        for ax, groups in [(l, [d]), (r, [d[d.Group == c] for c in C])]:
            ax.set_title("Overall" if ax == l else "By diagnosis", fontsize=12)
            for i, g in enumerate(groups):
                col = ink if ax == l else colors[i]
                label = None if ax == l else f"{C[i]}  ({len(g)})"
                if sex:
                    v = g.Female.value_counts().reindex([0, 1], fill_value=0)
                    bars = ax.bar(
                        np.arange(2) + (i - (len(groups) - 1) / 2) * 0.26,
                        v,
                        width=0.24 if ax == r else 0.5,
                        color=col,
                        label=label,
                    )
                    ax.bar_label(bars, padding=3, fontsize=9)
                    ax.set_xticks([0, 1], ["Male", "Female"])
                    ax.set_ylim(0, 410 if ax == l else 1.4 * v.max() + ax.get_ylim()[1] * 0.2)
                else:
                    ax.hist(
                        g.AGE,
                        bins=np.arange(45, 106, 5),
                        histtype="step" if ax == r else "bar",
                        lw=2,
                        color=col,
                        label=label,
                        rwidth=0.93,
                    )
                    ax.set_xlabel("Age (years)")
            if sex:
                ax.set_ylim(0, max(b.get_height() for b in ax.patches) * 1.45)
            ax.set_ylabel("Participants")
            if not sex and ax == r:
                ax.set_ylim(0, ax.get_ylim()[1] * 1.21)
            if ax == r:
                ax.legend(
                    ncol=3,
                    fontsize=8,
                    frameon=False,
                    loc="upper center",
                    columnspacing=0.9,
                    handlelength=1,
                )
        save(fig, "sex_distribution" if sex else "age_distribution")


def framework() -> None:
    """Draw the MRI and clinical branches, fusion layers and diagnostic outputs."""
    f = plt.figure(figsize=(13, 6.5))
    head(
        f,
        "Multimodal diagnosis and explanation",
        "ADNI development and held-out testing    /    OASIS-3 external evaluation    /    MIRIAD external CN vs dementia evaluation",
    )
    ax = f.add_axes([0.02, 0.04, 0.96, 0.76])
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, lines: list[str], c: str) -> None:
        """Draw a labelled architecture block at the specified figure coordinates."""
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.006,rounding_size=.018",
                facecolor=c + "0e",
                edgecolor=c,
                lw=1.3,
            )
        )
        ax.text(x + 0.014, y + h - 0.055, title, color=c, weight="bold", fontsize=12, va="top")
        ax.text(x + 0.014, y + h - 0.135, lines, fontsize=10.5, linespacing=1.55, va="top")

    def arrow(a: tuple[float, float], b: tuple[float, float]) -> None:
        """Connect two architecture blocks in the direction of information flow."""
        ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": "#63798a", "lw": 1.6})

    box(
        0.01,
        0.547,
        0.27,
        0.425,
        "01   Structural MRI",
        "Registered T1 volumes\n128 × 128 × 128 input grid\nDenseNet-121 or SFCN\n128-dimensional embedding",
        blue,
    )
    box(
        0.01,
        0.04,
        0.27,
        0.425,
        "02   Clinical data",
        "Seven harmonized variables\nADNI training medians\nNeural tabular encoder\n64-dimensional embedding",
        green,
    )
    box(
        0.355,
        0.04,
        0.29,
        0.932,
        "03   Model comparisons",
        "Unimodal baselines\nMRI only and clinical only\n\nIntermediate fusion\nConcatenation, gating, attention,\nresidual and bilinear fusion\n\nLate fusion\nCombine classifier scores\n\nModality dropout\nTrain and test missing inputs",
        ink,
    )
    box(
        0.72,
        0.547,
        0.27,
        0.425,
        "04   Classification",
        "CN  ·  MCI  ·  Dementia\nThree-class and pairwise tasks\nParticipant-separated folds\nLocked external evaluation",
        blue,
    )
    box(
        0.72,
        0.04,
        0.27,
        0.425,
        "05   Explanation",
        "Grad-CAM++ and Score-CAM\nShapley values and gradients\nRegional perturbation tests\nRepeatability and controls",
        green,
    )
    for y in [0.25, 0.76]:
        arrow((0.288, y), (0.348, y))
        arrow((0.653, y), (0.712, y))
    save(f, "Modelling_Framework")


def clinical(
    h: str,
    tag: str,
    co: str,
    data: dict[str, np.ndarray] | None = None,
    order: np.ndarray | None = None,
) -> np.ndarray:
    """Plot class contributions and return the feature order for reuse across cohorts."""
    d = np.load(D / f"{h}_clinical.npz") if data is None else data
    methods = ["sh", "ig"] if data is None else ["sh"]
    x, s = d["values"], d["sh"]
    cm = LinearSegmentedColormap.from_list("values", ["#1867bd", "#8174ae", "#d82560"])
    means = [np.average(abs(d[key]), axis=0, weights=d["weight"]) for key in methods]
    if order is None:
        order = np.argsort(-means[0].mean(1))
    for j, c in enumerate(C):
        f, ax = plt.subplots(figsize=(6.4, 3.22) if h == "ADNI" else (7.3, 5.5))
        f.subplots_adjust(left=0.205, right=0.86, top=0.79, bottom=0.155)
        head(
            f,
            f"{co}   /   {c}",
            f"Clinical classifier   •   {len(x):,} visits   •   One point per visit",
        )
        if h == "ADNI":
            for t in list(f.texts):
                t.remove()
            f.subplots_adjust(left=0.21, right=0.865, top=0.85, bottom=0.21)
            f.text(0.03, 0.91, c, weight="bold", fontsize=13)
            f.text(0.86, 0.91, f"ADNI   /   {len(x):,} visits", ha="right", fontsize=11)
        ax.axvline(0, color="#8ea1b1", zorder=0)
        rng = np.random.default_rng(42)
        for row, k in enumerate(np.argsort(-means[0][:, j])):
            a = s[:, k, j]
            v = x[:, k]
            low, high = np.nanpercentile(v, [1, 99])
            rgb = cm(np.clip((v - low) / max(high - low, 1e-7), 0, 1))
            rgb[np.isnan(v)] = mpl.colors.to_rgba("#9099a0")
            bins = np.round(a / max(np.ptp(s[:, :, j]), 0.01) * 115)
            y = np.zeros(len(a))
            for b in np.unique(bins):
                ii = rng.permutation(np.where(bins == b)[0])
                y[ii] = np.linspace(-1, 1, len(ii)) * min(0.345, 0.022 * (len(ii) - 1))
            ax.scatter(a, row + y, c=rgb, s=9 if h == "ADNI" else 5, alpha=0.77, lw=0)
            ax.axhline(row, color="#e2e9ed", zorder=-1, lw=0.7)
            ax.text(
                -0.025,
                row,
                names[k],
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=11 if h == "ADNI" else 10,
            )
        ax.set(yticks=[], ylim=(6.6, -0.6), xlabel="Shapley contribution to class logit")
        ax.spines.left.set_visible(False)
        cb = f.colorbar(
            mpl.cm.ScalarMappable(cmap=cm), cax=f.add_axes([0.89, 0.23, 0.017, 0.48]), ticks=[0, 1]
        )
        cb.ax.set_yticklabels(["Low", "High"])
        cb.set_label("Feature value" if h != "ADNI" else "")
        if h != "ADNI":
            f.text(
                0.04,
                0.036,
                "Gray points indicate missing values imputed from ADNI training medians.",
                fontsize=9,
            )
        if data is not None and h != "ADNI":
            plt.close(f)
        else:
            save(f, "shap_summary_" + c + tag)
    for i, key in enumerate(["shap", "ig"][: len(methods)]):
        f, ax = plt.subplots(figsize=(4.85, 3.25))
        f.subplots_adjust(left=0.31, right=0.99, top=0.85, bottom=0.13)
        f.text(
            0.31,
            0.91,
            co
            + "   /   "
            + (["SHAP", "Integrated Gradients"][i] if data is None else "XGBoost TreeSHAP"),
            weight="bold",
            fontsize=12,
        )
        a = means[i][order]
        mx = np.max(means) if data is None else 1.0
        ax.imshow(a, cmap="Blues", aspect="auto", vmin=0, vmax=mx)
        ax.set_xticks(range(3), C)
        ax.set_yticks(range(7), np.array(names)[order])
        for (y, x0), v in np.ndenumerate(a):
            ax.text(
                x0, y, f"{v:.3f}", ha="center", va="center", color="white" if v > 0.55 * mx else ink
            )
        ax.tick_params(length=0, pad=5, labelsize=10)
        save(f, key + "_importance_heatmap_by_class" + tag)
    return order


def bars(rows: list[dict[str, np.ndarray]], i: int, co: str, tag: str) -> None:
    """Show clinical contributions to the predicted class with each participant's MRI fixed."""
    f, axs = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True)
    f.subplots_adjust(top=0.68, bottom=0.16, left=0.128, right=0.97, wspace=0.15)
    head(
        f,
        co + "   /   " + model[i] + " · DenseNet-121",
        "Clinical Shapley values for the predicted class with MRI held fixed. Blue increases the logit and red decreases it.",
    )
    lim = max(np.max(abs(r["sh"])) for r in rows) * 1.13
    for j, (ax, r) in enumerate(zip(axs, rows)):
        v = r["sh"]
        ax.barh(range(7), v, color=np.where(v >= 0, blue, red), height=0.62)
        ax.axvline(0, color=ink, lw=0.8)
        ax.set(yticks=range(7), yticklabels=names, xlim=(-lim, lim), ylim=(6.6, -0.6))
        ax.set_title(f"{C[j]}   →   {C[r['p'].argmax()]}", fontsize=12, pad=10)
        ax.set_xlabel("Logit contribution")
    save(f, "tabular_shap_per_class_" + ["", "concat", "cross_attn"][i] + tag)


def scans(
    imgs: list[np.ndarray], rows: list[dict[str, np.ndarray]], i: int, co: str, tag: str, kind: str
) -> None:
    """Display raw MRI slices or normalized activation overlays for a single cohort."""
    aff = nib.load(OUT / "atlas.nii.gz").affine
    zs = np.rint((np.arange(-24, 47, 14) - aff[2, 3]) / aff[2, 2]).astype(int)
    f = plt.figure(figsize=(13, 7.45))
    title = {"grad": "Grad-CAM++", "score": "Score-CAM", "raw": "Structural T1 MRI"}[kind]
    raw = kind == "raw"
    f.text(0.025, 0.942, title if raw else model[i] + "   /   " + title, fontsize=18, weight="bold")
    f.text(
        0.975,
        0.945,
        co + (" test set" if raw else "   /   DenseNet-121"),
        ha="right",
        fontsize=13,
    )
    for j, (img, r) in enumerate(zip(imgs, rows)):
        bottom = 0.662 - j * 0.246
        f.text(0.024, bottom + (0.105 if raw else 0.159), C[j], fontsize=15, weight="bold")
        if not raw:
            k = r["p"].argmax()
            col = red if k != j else green
            for dy, v in [(0.101, "Predicted"), (0.068, C[k]), (0.024, f"{r['p'].max():.1%}")]:
                f.text(
                    0.024,
                    bottom + dy,
                    v,
                    fontsize=10 if dy == 0.101 else 12,
                    color=ink if dy == 0.101 else col,
                    weight="bold" if dy == 0.068 else "normal",
                )
            heat = to_grid(torch.tensor(r[kind])[None, None], str(r["backbone"]) == "sfcn")[
                0, 0
            ].numpy()
            assert np.ptp(heat) > 0 and np.isfinite(heat).all()
            heat = (heat - heat.min()) / np.ptp(heat)
            if k != j:
                f.add_artist(
                    Rectangle(
                        (0.162, bottom - 0.003),
                        0.818,
                        0.232,
                        fill=False,
                        lw=2,
                        ec=red,
                        transform=f.transFigure,
                    )
                )
        vmax = np.percentile(img, 99.95)
        for jj, z in enumerate(zs):
            left = 0.164 + jj * 0.136
            ax = f.add_axes([left, bottom, 0.134, 0.226])
            ax.imshow(img[z], origin="lower", cmap="gray", vmin=0, vmax=vmax, aspect="auto")
            if not raw:
                ax.imshow(
                    heat[z], origin="lower", cmap="jet", alpha=0.45, vmin=0, vmax=1, aspect="auto"
                )
            ax.set_axis_off()
            if j == 2:
                f.text(
                    left + 0.067,
                    0.137,
                    f"z = {aff[2, 2] * z + aff[2, 3]:.0f} mm",
                    fontsize=10,
                    ha="center",
                )
    if raw:
        f.text(
            0.024,
            0.055,
            "The same ADNI participants are shown in the saliency maps. Axial levels are approximate template coordinates.",
        )
    else:
        f.text(
            0.024, 0.078, "Rows show reference diagnoses. Red outlines mark errors.", fontsize=10
        )
        f.text(
            0.024,
            0.043,
            "Maps target the predicted class and are scaled within each scan.",
            fontsize=10,
        )
        cb = f.add_axes([0.644, 0.072, 0.331, 0.018])
        f.colorbar(
            mpl.cm.ScalarMappable(cmap="jet"), cax=cb, orientation="horizontal", ticks=[0, 0.5, 1]
        )
        cb.set_title("Relative activation", fontsize=10)
    save(
        f,
        "brain_slices_sharp"
        if raw
        else ("gradcampp_grid" if kind == "grad" else "scorecam_grid") + suffix[i] + tag,
    )


def bundle() -> None:
    """Combine the original panel series and record the graphic names in caption order."""
    files = []
    for src in ["sn-article", "supplimentary"]:
        tex = Path("Manuscript/Paper", src + ".tex").read_text()
        for num, block in enumerate(
            re.findall(r"\\begin\{figure\}(.+?)\\end\{figure\}", tex, re.DOTALL), 1
        ):
            for file in re.findall(r"figures/([^}]+)\.pdf", block):
                files.append(
                    (
                        ("Fig. " if src == "sn-article" else "Fig. S") + str(num),
                        file,
                        file.replace("summary_AD", "summary_Dementia"),
                    )
                )
    assert len(files) == 29, len(files)
    files.append(("Extra", "", "scorecam_grid_oasis3"))
    pd.DataFrame(files, columns=["figure", "original_stem", "revised_stem"]).to_csv(
        out / "index.csv", index=False
    )
    subprocess.run(
        ["pdfunite", *[str(out / (n + ".pdf")) for _, _, n in files], str(out / "All_figures.pdf")],
        check=True,
    )


if __name__ == "__main__":
    demog()
    framework()
    for h, tag, co in zip(H, ["", "_oasis3"], ["ADNI", "OASIS-3"]):
        clinical(h, tag, co)
        imgs = [read(path) for path in cases(h).processed_path]
    from mxai.explainability.render_categories import render

    render()
