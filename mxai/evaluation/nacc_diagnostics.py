"""Reproduce NACC selection summaries, class metrics and window sensitivity from saved outputs."""

import argparse
import os
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score


def selection(primary, out):
    audit = pd.read_csv(primary / "audit.csv", low_memory=False)
    rows = []
    for decision, expected in [("selected", 5192), ("missing_same_visit_predictor", 1260)]:
        group = audit[audit.decision == decision]
        assert len(group) == expected and group.gap_days.le(180).all()
        spacing = group.spacing_mm.str.split("x", expand=True).astype(float)
        row = dict(
            group=decision,
            visits=len(group),
            participants=group.subject_id.nunique(),
            female_percent=100 * group.Female.mean(),
            isotropic_percent=100 * spacing.sub(1).abs().lt(0.001).all(axis=1).mean(),
        )
        row.update(group.Group.value_counts().to_dict())
        for col in ["AGE", "PTEDUCAT", "gap_days", "template_r"]:
            row[col + "_mean"] = group[col].mean()
            row[col + "_sd"] = group[col].std()
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "selection.csv", index=False)


def report(root, out):
    out.mkdir(parents=True, exist_ok=True)
    primary = root / "primary5192"
    selection(primary, out)
    g = pd.read_csv(primary / "transfer/NACC_index.csv")
    y = pd.Index(["CN", "MCI", "Dementia"]).get_indexer(g.Group)
    with np.load(primary / "five/NACC.npz") as saved:
        z = dict(saved)
    m = pd.read_csv(primary / "multimodal_cohort.csv", low_memory=False)
    stack_file = pd.read_csv(primary / "multimodal_predictions.csv")
    assert np.array_equal(z["session"], g.session) and m.image.equals(stack_file.image)
    stack = stack_file.set_index(m.session).loc[g.session, ["p_CN", "p_MCI", "p_Dementia"]].values
    assert abs(roc_auc_score(y, stack, multi_class="ovr") - 0.770798) < 1e-6
    ids, i = np.unique(g.subject_id, return_inverse=True)
    w = np.random.default_rng(43).multinomial(len(ids), np.ones(len(ids)) / len(ids), size=1000)[
        :, i
    ]
    scores = pd.read_csv(primary / "five/NACC_scores.csv").set_index("model")
    fig, axs = plt.subplots(3, 3, figsize=(10, 10.5), layout="constrained")
    rows = []
    for ax, (k, name) in zip(
        axs.flat,
        [
            ("clinical_masked", "Clinical · masked"),
            ("clinical_refit", "Clinical · refit"),
            ("stack", "Logistic stack"),
            *[
                (b + "_residual_" + s, h + " · " + s)
                for b, h in [("sfcn", "SFCN"), ("dense", "DenseNet-121")]
                for s in ["original", "masked", "refit"]
            ],
        ],
    ):
        p = stack if k == "stack" else z[k]
        pred = p.argmax(1)
        c = confusion_matrix(y, pred)
        a = c / c.sum(1)[:, None]
        assert c.sum(1).tolist() == [3578, 1211, 403]
        support = w @ (y[:, None] == np.arange(3)).astype(float)
        correct = w @ ((y[:, None] == np.arange(3)) & (y == pred)[:, None]).astype(float)
        lo, hi = np.percentile(correct / support, [2.5, 97.5], axis=0)
        if k != "stack":
            assert np.allclose(
                a.diagonal(),
                scores.loc[k, ["recall_CN", "recall_MCI", "recall_Dementia"]].astype(float),
            )
        print(name, c[2], lo[2], hi[2])
        ax.imshow(a, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(name, fontsize=14, weight="bold", pad=8)
        ax.set_xticks(range(3), ["CN", "MCI", "Dem."], fontsize=12)
        ax.set_yticks(range(3), ["CN", "MCI", "Dem."], fontsize=12)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for t in range(3):
            for u in range(3):
                ax.text(
                    u,
                    t,
                    f"{c[t, u]:,}\n{a[t, u] * 100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="white" if a[t, u] > 0.55 else "#102446",
                )
            pr = f"{c[t, t] / c[:, t].sum():.3f}" if c[:, t].sum() else "--"
            f = 2 * c[t, t] / (c[:, t].sum() + c[t].sum())
            rows.append(
                " & ".join(
                    [
                        name.replace(" · ", " ") if not t else "",
                        ["CN", "MCI", "Dementia"][t],
                        pr,
                        f"{a[t, t]:.3f} [{lo[t]:.3f}, {hi[t]:.3f}]",
                        f"{f:.3f}",
                    ]
                )
                + r"\\"
            )
        rows.append(r"\midrule")
    fig.supylabel("Reference diagnosis", fontsize=14)
    fig.supxlabel("Predicted class", fontsize=14)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=220)
    plt.close(fig)
    Image.open(buffer).convert("RGB").save(out / "nacc_errors.png")
    (out / "class_metrics.tex").write_text("\n".join(rows[:-1]))
    q = pd.read_csv(root / "evaluation/transfer/NACC_index.csv")
    with np.load(root / "evaluation/transfer/NACC_predictions.npz") as saved:
        pr = saved["sfcn_residual_five"]
    assert q.session.is_unique and g.session.is_unique
    assert q.set_index("session").loc[g.session, "Group"].tolist() == g.Group.tolist()
    archive = pd.read_csv(root / "evaluation/multimodal_cohort.csv", low_memory=False)
    gap = archive.set_index("session").loc[q.session, "days_visit_minus_scan"].abs().to_numpy()
    assert np.array_equal(gap <= 180, q.session.isin(g.session))
    for days in [365, 180]:
        sel = gap <= days
        yy = pd.Index(["CN", "MCI", "Dementia"]).get_indexer(q.Group[sel])
        print(
            days,
            "days: visits, AUROC, dementia row",
            len(yy),
            roc_auc_score(yy, pr[sel], multi_class="ovr"),
            confusion_matrix(yy, pr[sel].argmax(1))[2],
        )
    old = pr[q.set_index("session").index.get_indexer(g.session)]
    print(
        "Changed class assignments after harmonization:",
        sum(old.argmax(1) != z["sfcn_residual_original"].argmax(1)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/adni/NACC/202609"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    report(args.root, args.output or args.root / "primary5192" / "diagnostics")
