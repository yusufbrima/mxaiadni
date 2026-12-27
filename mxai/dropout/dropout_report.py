"""Aggregate-only reporting of modality dropout with an architecture-matched control."""

import pandas as pd
import numpy as np
from mxai.config import RESULTS_DIR

ROOT = RESULTS_DIR / "revision" / "modality_dropout"
ARCHS = ["baseline", "concat", "gate", "attention", "residual", "bilinear"]
LABELS = ["A1 Fixed", "A2 Concat", "A3 Gate", "A4 Cross-attn.", "A5 Residual", "A6 Bilinear"]
BACKBONES = ["sfcn", "dense"]
TASKS = ["CN_MCI_Dementia", "CN_Dementia", "CN_MCI", "MCI_Dementia"]
COHORTS = ["ADNI", "OASIS3", "MIRIAD", "MIRIAD_longitudinal"]
CONDITIONS = ["both", "clinical", "vision"]


def report(add, table):
    s = pd.read_csv(ROOT / "results.csv")
    assert len(s) == 2880 and s.selected.sum() == 360
    chosen = pd.read_csv(ROOT / "chosen.csv")
    assert len(chosen) == 48
    d = s[s.selected].copy()
    d["control"] = d.auroc - d.delta
    t = d[d.task == TASKS[0]].set_index(["cohort", "backbone", "arch", "condition"])
    add(r"""\clearpage
\section{Training with modality dropout}
We asked whether randomly hiding an entire input during training improved discrimination when a modality was absent at inference, and whether it reduced performance with complete inputs. This secondary analysis followed the initial fusion experiments. We used simulated missingness on matched visits.

\subsection{Design and controls}
We froze the SFCN, DenseNet-121 and neural clinical classifiers. For each MRI backbone and each task we paired the MRI and clinical embeddings from classifiers fitted on the same training participants. A1 used a fixed concatenation head. For A2--A6 we searched the same 30 hyperparameter configurations per architecture, task and backbone with both modalities present. The heads used projected concatenation, gated fusion, bidirectional cross-attention over four learned tokens per stream, a residual clinical shortcut, or factorized bilinear interactions. We selected the highest mean AUROC across five participant-disjoint ADNI development folds.

We then trained a separate fusion head from the same initialization for every schedule, holding minibatch order, optimizer settings and ordinary unit dropout fixed within each comparison. On each training presentation, a random draw determined whether to hide MRI, hide clinical features or retain both. A two-element availability mask identified the remaining inputs. We suppressed interactions with unavailable inputs. The residual head used MRI logits when clinical data were absent. All loss gradients updated only the fusion head.

\subsection{Training schedules}
C1 provided the no-dropout control. Percentages are mutually exclusive removal probabilities per training presentation. The last column counts how often each schedule was selected across the 48 architecture, task and backbone combinations.""")
    folds = pd.read_csv(ROOT / "folds.csv")
    controls = folds.groupby("schedule")[["p_mri", "p_clinical"]].first()
    table(
        ["Schedule", "Hide MRI (\\%)", "Hide clinical (\\%)", "Both present (\\%)", "Selected"],
        [
            [
                k,
                f"{a * 100:g}",
                f"{b * 100:g}",
                f"{(1 - a - b) * 100:g}",
                int((chosen.schedule == k).sum()),
            ]
            for k, (a, b) in controls.iterrows()
        ],
    )
    add(
        r"""We scored each schedule using mean fold AUROC with weights of 0.6 for complete pairs and 0.2 each for clinical-only and MRI-only inference. C1 was eligible. We refitted all schedules on ADNI development data and locked the selections before scoring the cohorts. This produced 384 fitted fusion heads. The earlier fine-tuning experiment allowed encoder updates and is a separate analysis. All subsequent differences compare a trained head with its own C1 control under the same input condition."""
    )
    for cohort in ["ADNI", "OASIS3"]:
        title = "ADNI test" if cohort == "ADNI" else "OASIS-3"
        add(r"\clearpage\subsection{Three-class discrimination on " + title + "}")
        add(
            r"""Each cell reports AUROC with the control schedule followed by AUROC with the development-selected schedule. Clinical and MRI columns identify the sole available modality. The two blocks use the same visits."""
        )
        for b, title in zip(BACKBONES, ["SFCN", "DenseNet-121"]):
            add(r"\subsubsection{" + title + "}")
            rows = []
            for a, name in zip(ARCHS, LABELS):
                vals = [t.loc[cohort, b, a, k] for k in CONDITIONS]
                rows.append(
                    [name, vals[0].schedule, *[f"{r.control:.3f} / {r.auroc:.3f}" for r in vals]]
                )
            table(["Head", "Schedule", "Both", "Clinical", "MRI"], rows)
        add(r"""\subsubsection{Standalone comparators}
We compared each masked model with the original classifier trained for its available modality. The table shows the standalone AUROC, followed by the mean selected-head AUROC across the six architectures and its difference from the standalone classifier. These means are descriptive summaries of the same subjects.""")
        rows = []
        for b, title in zip(BACKBONES, ["SFCN", "DenseNet-121"]):
            for cond, label in [("clinical", "Clinical"), ("vision", "MRI")]:
                r = d[
                    (d.task == TASKS[0])
                    & (d.cohort == cohort)
                    & (d.backbone == b)
                    & (d.condition == cond)
                ]
                assert len(r) == 6 and np.ptp(r.unimodal.to_numpy()) < 1e-8
                rows.append(
                    [
                        title,
                        label,
                        r.unimodal.mean(),
                        r.auroc.mean(),
                        f"{r.vs_unimodal.mean():+.3f}",
                    ]
                )
        table(["Backbone", "Input", "Standalone", "Mean selected", "Difference"], rows)
    add(r"""\clearpage\subsection{Dropout effects across tasks}
For each cohort and task we averaged the change in AUROC from C1 over six architectures and two MRI backbones. Positive values indicate that training under the selected schedule improved discrimination under that inference condition. The averages describe the fixed set of architectures. They do not constitute independent replications.""")
    rows = []
    for cohort, title in zip(COHORTS, ["ADNI", "OASIS-3", "MIRIAD", "MIRIAD visits"]):
        for task, label in zip(
            TASKS, ["Three classes", "CN vs dementia", "CN vs MCI", "MCI vs dementia"]
        ):
            sub = d[(d.cohort == cohort) & (d.task == task)]
            if sub.empty:
                continue
            assert len(sub) == 36
            rows.append(
                [
                    title,
                    label,
                    *[f"{sub[sub.condition == k].delta.mean():+.3f}" for k in CONDITIONS],
                ]
            )
    table(["Cohort", "Task", "Both", "Clinical", "MRI"], rows)
    add(r"""\subsection{Three-class sensitivity to the dropout schedule}
The table reports mean AUROC across the 12 backbone and architecture combinations, without choosing a schedule on either evaluation cohort. Each triplet lists complete, clinical-only and MRI-only inference.""")
    means = s[s.task == TASKS[0]].groupby(["schedule", "cohort", "condition"]).auroc.mean()
    table(
        ["Schedule", "ADNI both", "Clinical", "MRI", "OASIS-3 both", "Clinical", "MRI"],
        [
            [k, *[means.loc[k, c, cond] for c in COHORTS[:2] for cond in CONDITIONS]]
            for k in controls.index
        ],
    )
    add(
        r"""We calculated paired differences using 2,000 participant bootstrap samples within each cohort. The accompanying aggregate tables contain model-specific intervals conditional on fitted weights. They do not adjust for multiple testing or variation across training seeds. We simulated removal of a whole modality. This does not establish robustness to nonrandom missingness, partial data corruption or different clinical acquisition practices. MIRIAD lacked four clinical predictors even when the clinical branch was available, and observed baseline MMSE ranges were disjoint."""
    )
    d.to_csv(ROOT / "paired_summary.csv", index=False)
    add(
        r"""The MRI-only mean improvement for MCI versus dementia was driven by DenseNet-121 gated fusion. With no dropout, the gated head gave AUROCs of 0.294 on ADNI and 0.330 on OASIS-3 when clinical data were hidden. C5 raised these to 0.724 and 0.678, respectively, close to the standalone DenseNet-121 scores of 0.715 and 0.682. Median changes across the 12 combinations were close to zero on both cohorts. This example indicates recovery from a poorly performing missing-input control and provides little evidence of an advantage over the standalone MRI classifier."""
    )
