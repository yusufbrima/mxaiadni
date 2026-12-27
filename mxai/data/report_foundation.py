"""Aggregate de-identified overview from the frozen, session-level manifests."""

import hashlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from mxai.data.build_foundation import FEATURES, IMAGE, OUT, CLASSES
from mxai.data.align_clinical import TESTS, LABELS, DATA_DIR


def shift_plot():
    shift = pd.read_csv(OUT / "shift.csv")
    heat = shift.pivot(index="feature", columns="stage", values="smd").loc[
        FEATURES + IMAGE + ["gap_days"], ["All"] + CLASSES
    ]
    fig, ax = plt.subplots(figsize=(7, 8.5))
    im = ax.imshow(heat, aspect="auto", vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_yticks(range(len(heat)), heat.index)
    ax.set_xticks(range(len(heat.columns)), heat.columns)
    ax.xaxis.tick_top()
    for (i, j), v in np.ndenumerate(heat.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:+.2f}" if np.isfinite(v) else "NA",
            ha="center",
            va="center",
            color="white" if abs(v) > 0.55 else "#111827",
            fontsize=10,
        )
    ax.axhline(len(FEATURES) - 0.5, color="white", lw=3)
    ax.set_title("OASIS-3 minus ADNI", pad=20, fontsize=16)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, extend="both")
    cb.set_label("Standardized mean difference")
    fig.tight_layout()
    fig.savefig(OUT / "shift.png", dpi=160)
    plt.close(fig)


def main():
    audit = pd.read_csv(OUT / "audit.csv")
    selected = audit[audit.decision.eq("selected")]
    inventory = []
    for cohort in ["ADNI", "OASIS3"]:
        registry = pd.read_csv(LABELS / f"{cohort}_audit.csv", usecols=["processed_path", "status"])
        files = pd.DataFrame(
            {
                "processed_path": sorted(
                    str(p) for p in (DATA_DIR / f"{cohort}_PROCESSED").glob("*.nii*") if p.is_file()
                )
            }
        )
        listing = files.merge(
            registry, on="processed_path", how="outer", indicator=True, validate="1:1"
        )
        listing["cohort"] = cohort
        listing["status"] = listing.status.fillna("outside_original_registry")
        inventory.append(listing)
    tracking = pd.concat(inventory).merge(
        audit[["processed_path", "decision"]], on="processed_path", how="left", validate="1:1"
    )
    assert tracking.status.eq("included").equals(tracking.decision.notna())
    tracking.to_csv(OUT / "inventory.csv", index=False)
    tracking.groupby(["cohort", "status", "decision"], dropna=False).size().rename("n").to_csv(
        OUT / "flow.csv"
    )
    sessions = audit.groupby(["cohort", "session"]).agg(
        files=("session", "size"),
        stage=("Group", "first"),
        gap=("gap_days", "first"),
        passed=("qc", lambda s: s.eq("pass").sum()),
        retained=("decision", lambda s: s.eq("selected").sum()),
    )
    sessions.to_csv(OUT / "sessions.csv")
    for name, rows in audit.groupby("cohort"):
        print(
            name,
            "files",
            len(rows),
            "sessions",
            rows.session.nunique(),
            "QC pass",
            rows.qc.eq("pass").sum(),
            "duplicate voxel extras",
            rows.voxel_hash.dropna().duplicated().sum(),
            "duplicate file extras",
            rows.file_hash.dropna().duplicated().sum(),
        )
        print("session failures", sessions.loc[name].passed.eq(0).sum())
    print(pd.read_csv(OUT / "windows.csv").to_string(index=False))
    print(selected.groupby("cohort")[FEATURES].agg(lambda s: s.isna().mean()).to_string())
    selected.groupby("cohort")[[f + "_offset" for f in TESTS] + ["gap_days"]].agg(
        lambda v: v.abs().median()
    ).to_csv(OUT / "median_absolute_days.csv")
    print(selected.groupby("cohort").subject_id.nunique())
    print(selected.groupby(["cohort", "Group"]).subject_id.nunique())
    print(selected.groupby("cohort").gap_days.median())
    shift_plot()
    with (OUT / "SHA256SUMS").open("w") as dst:
        for path in sorted(OUT.rglob("*")):
            if (
                "cache" not in path.parts
                and path.is_file()
                and path.name not in ("SHA256SUMS", "previews.npy")
            ):
                dst.write(
                    f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(OUT)}\n"
                )


if __name__ == "__main__":
    main()
