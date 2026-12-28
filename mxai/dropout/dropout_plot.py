"""Plot paired dropout effects across all three-class models, without test selection."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from mxai.dropout.dropout_report import ARCHS, BACKBONES, CONDITIONS, LABELS, ROOT, TASKS


def plot() -> None:
    """Plot AUROC changes against the matched control, labelled by MRI/clinical dropout rates."""
    Path("Manuscript/build").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "selected_results.csv")
    df = df[df.task.eq(TASKS[0])].set_index(["backbone", "arch", "cohort", "condition"])
    keys = [(b, a) for b in BACKBONES for a in ARCHS]
    rates = dict(
        zip(
            [f"C{i}" for i in range(1, 9)],
            ["0/0", "5/5", "12.5/12.5", "25/25", "20/5", "5/20", "40/10", "10/40"],
        )
    )
    labels = [
        f"{b}   {a[3:]}   {rates[df.loc[(k[0], k[1], 'ADNI', 'both')].schedule]}"
        for b in ["SFCN", "DenseNet"]
        for a, k in zip(LABELS, keys[:6] if b == "SFCN" else keys[6:])
    ]
    colors = ["#116f72", "#a14e2d"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 7.6), sharey=True)
    fig.subplots_adjust(left=0.275, right=0.973, top=0.78, bottom=0.19, wspace=0.12)
    fig.text(
        0.034,
        0.945,
        "Does training with missing modalities improve three-class macro AUROC?",
        fontsize=16,
        weight="bold",
        color="#162e40",
    )
    fig.text(
        0.034,
        0.904,
        "Development-selected schedule minus the matched no-dropout control, with paired 95% bootstrap intervals.",
        fontsize=11,
        color="#364858",
    )
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color=c, label=n, markersize=5, lw=1.6)
            for c, n in zip(colors, ["ADNI test", "OASIS-3"])
        ],
        loc="upper left",
        bbox_to_anchor=(0.025, 0.899),
        frameon=False,
        ncol=2,
    )
    for ax, cond, title in zip(axs, CONDITIONS, ["Both inputs", "Clinical only", "MRI only"]):
        ax.set_title(title, fontsize=12, weight="bold", color="#162e40", pad=10)
        ax.set_ylim(11.65, -0.65)
        ax.axvspan(-1, 0, color="#f2f5f8")
        ax.axvline(0, color="#425563", lw=1)
        ax.axhline(5.5, color="#bac6cc", lw=1)
        ax.set_yticks(range(12), labels, fontsize=9)
        ax.tick_params(length=0, pad=6, colors="#263848")
        for j, (cohort, col) in enumerate(zip(["ADNI", "OASIS3"], colors)):
            for i, (b, a) in enumerate(keys):
                r = df.loc[(b, a, cohort, cond)]
                y = i + (j - 0.5) * 0.30
                if r.schedule == "C1":
                    if j == 0:
                        ax.text(
                            0,
                            i,
                            "Control",
                            color="#656c70",
                            fontsize=8,
                            ha="center",
                            va="center",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                        )
                else:
                    ax.plot([r.delta_low, r.delta_high], [y, y], color=col, lw=1.2)
                    ax.plot(r.delta, y, "o", color=col, ms=4)
        ax.spines[:].set_visible(False)
        sub = df.xs(cond, level="condition")
        lim = max(
            0.015, np.ceil(sub[["delta_low", "delta_high"]].abs().to_numpy().max() * 100) / 100
        )
        ax.set_xlim(-lim * 1.08, lim * 1.08)
        ax.set_xticks([-lim, 0, lim])
        ax.xaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
        ax.grid(axis="x", lw=0.4, color="#b6c5cc")
    fig.text(
        0.034,
        0.093,
        "Positive changes favor the selected schedule. The horizontal scales differ across panels.",
        fontsize=10,
    )
    fig.text(
        0.034,
        0.057,
        "Labels give MRI / clinical dropout (%). Control means no dropout. Intervals resample participants and are unadjusted for multiplicity.",
        fontsize=9,
        color="#364858",
    )
    for ext in ["pdf", "png"]:
        fig.savefig(Path("Manuscript/build") / ("dropout_effects." + ext), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    plot()
