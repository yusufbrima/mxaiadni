"""Choose by ADNI five-fold complete-input AUROC, never by evaluation predictions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

R = Path("results/revision")


def choose() -> pd.DataFrame:
    """Select the top mean development AUROC per task and architecture with both inputs present."""
    vision = pd.read_csv(R / "vision_reference/verified_tuning.csv")
    vision["arch"] = "vision"
    vision["backbone"] = vision.model.str.replace("_tuned", "", regex=False)
    vision["schedule"] = "tuned"
    inter = pd.read_csv(R / "intermediate/selected.csv")
    inter["schedule"] = "adapted"
    drop = pd.read_csv(R / "modality_dropout/means.csv").rename(columns={"both": "auroc"})
    allrows = pd.concat([vision, inter, drop], ignore_index=True)
    allrows.arch = allrows.arch.replace({"baseline": "concat"})
    a = allrows[allrows.arch.isin(["vision", "concat", "attention"])]
    return a.loc[
        a.groupby(["task", "arch"]).auroc.idxmax(),
        ["task", "arch", "backbone", "schedule", "auroc"],
    ].set_index(["task", "arch"])


WIN = choose()
if __name__ == "__main__":
    print(WIN)
    WIN.to_csv(R / "explainability/validation/aggregates/category_selection.csv")
