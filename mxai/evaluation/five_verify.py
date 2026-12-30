"""Cross-check locked controls and independent metric reconstruction."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from mxai.dropout.dropout_train import batch
from mxai.dropout.dropout_train import fit as fit_head
from mxai.evaluation.five_train import (
    ARCHS,
    BACKBONES,
    CLASSES,
    DEST,
    OUT,
    ROOT,
    TASK,
    N,
    load,
)
from mxai.training.train_clinical import RECIPES, data, fit


def control():
    tr = pd.read_csv(ROOT / "manifest.csv").query("fold>=0")
    spec = load(OUT.parent / "clinical_neural" / TASK / "development.pt")
    obj, _ = fit(data(tr, CLASSES), 3, RECIPES.index(spec["params"]), spec["steps"])
    for k, v in obj.state_dict().items():
        torch.testing.assert_close(v, spec["state"][k])
    print("Original clinical weights reproduced")
    for b in BACKBONES:
        for k in ARCHS:
            orig = load(OUT / b / TASK / k / "C1.pt")
            model = fit_head(batch(b, TASK, "development"), orig["config"], (0.0, 0.0))
            for key, v in model.state_dict().items():
                torch.testing.assert_close(v, orig["head"][key])
            assert load(DEST / (b + "_" + k + ".pt"))["config"] == orig["config"]
            print("Reproduced", b, k)


def validate():
    for co in ["ADNI5", "OASIS3", "NACC"]:
        idx = pd.read_csv(N / "transfer" / f"{co}_index.csv")
        y = pd.Index(CLASSES).get_indexer(idx.Group)
        z = np.load(DEST / f"{co}.npz")
        assert np.array_equal(z["session"], idx.session) and idx.session.is_unique
        m = pd.read_csv(DEST / f"{co}_scores.csv").set_index("model")
        assert len(m) == 40
        for k, r in m.iterrows():
            p = z[k]
            a = p.argmax(1)
            assert np.allclose(
                [
                    roc_auc_score(y, p, multi_class="ovr"),
                    f1_score(y, a, average="macro"),
                    balanced_accuracy_score(y, a),
                    np.mean(a[y == 2] == 2),
                ],
                [r.auc, r.macro_f1, r.ba, r.recall_Dementia],
            )
            if k.endswith("_original"):
                ref = pd.read_csv(N / "transfer" / f"{co}_metrics.csv").set_index("model")
                assert np.isclose(ref.loc[k.replace("_original", "_five"), "auc"], r.auc)
        print("Checked", co, len(m), "models")


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    (control if "control" in sys.argv else validate)()
