"""Descriptive audit only. Legacy files lack probabilities and participant IDs.

Reconstruct clusters in the original sequential loader order. Check all labels
against that order. This cannot detect permutations within diagnostic groups.
"""

import pandas as pd
from mxai.config import RESULTS_DIR, EXPERIMENTS
from mxai.evaluation.evaluation import evaluate_scans


def audit():
    external = pd.read_csv(RESULTS_DIR / "OASIS3_Combined_Multimodal.csv")
    for groups in EXPERIMENTS.values():
        split = "_" + "_".join(groups) if groups else ""
        suffix = "_" + split if split else ""
        internal = pd.read_csv(RESULTS_DIR / f"test_split{split}.csv")
        oasis = external[external.Group.isin(groups)] if groups else external
        for cohort, frame, key in [("", internal, "PTID"), ("_oasis3", oasis, "subject_id")]:
            for fusion in ["concat", "cross_attn"]:
                name = f"multimodal_test_results_{fusion}{cohort}{suffix}.csv"
                old = pd.read_csv(RESULTS_DIR / name.replace("_results", "_predictions"))
                if "had_nan_probs" in old and old.had_nan_probs.any():
                    raise ValueError(f"Nonfinite predictions in {name}")
                evaluate_scans(
                    frame,
                    key,
                    sorted(frame.Group.unique()),
                    old.y_true,
                    old.y_pred,
                    None,
                    f"Legacy {fusion}",
                    RESULTS_DIR / "revision" / "legacy_audit" / name,
                )


if __name__ == "__main__":
    audit()
