"""Re-score the archived tabular comparator with the same preprocessing and intervals."""

import joblib
import pandas as pd
import torch
from mxai.evaluation.performance import OUT, ROOT
from mxai.evaluation.evaluation import evaluate_scans
from mxai.util import preprocess_oasis3_inference
from mxai.models.model import TabularClassifier


@torch.inference_mode()
def main():
    _, le, fitted = joblib.load(OUT / "model.joblib")
    frame = pd.read_csv(ROOT / "test_split.csv")
    data = preprocess_oasis3_inference(frame, fitted=fitted, label_encoder=le)
    model = TabularClassifier(data["X"].shape[1], len(le.classes_), dropout=0.6)
    model.load_state_dict(
        torch.load(
            ROOT.parent / "savedmodels/tabular_classifier_final.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()
    p = model(torch.tensor(data["X"], dtype=torch.float32)).softmax(1).numpy()
    evaluate_scans(
        frame,
        "PTID",
        le.classes_,
        data["y"],
        p.argmax(1),
        p,
        "TabularClassifier",
        OUT / "tabular_results_adni.csv",
    )


if __name__ == "__main__":
    main()
