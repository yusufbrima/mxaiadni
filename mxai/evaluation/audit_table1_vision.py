"""Descriptive replay of the archived Table 1 vision classifier. No model selection."""

from mxai.training.reference_vision import dense
from mxai.training.cache_medicalnet import Images
from mxai.models.sfcn_ukb import OUT
from mxai.models.medicalnet_vision import ROOT
from mxai.evaluation.evaluation import cluster_draws
from sklearn.metrics import roc_auc_score
import torch
import pandas as pd
import numpy as np


@torch.no_grad()
def main():
    old = pd.read_csv("results/test_split.csv")
    train = pd.read_csv("results/train_split.csv")
    assert train.Group.unique().tolist() == ["CN", "MCI", "AD"]
    assert set(old.PTID).isdisjoint(train.PTID) and old.processed_path.is_unique
    d = pd.read_csv(ROOT / "manifest.csv").query('split=="test" and cohort=="ADNI"')
    m = d.merge(
        old[["processed_path", "Group", "PTID"]],
        on="processed_path",
        validate="one_to_one",
        suffixes=("", "_old"),
    )
    assert len(m) == len(d) and (m.subject_id == m.PTID).all()
    sf = (
        pd.read_csv(OUT / "adni_test/CN_MCI_Dementia_predictions.csv")
        .set_index("session")
        .loc[m.session]
    )
    net = dense()
    net.load_state_dict(
        torch.load("savedmodels/small3dcnn.pth", map_location="cpu", weights_only=True)
    )
    net.eval().to(device="cuda", memory_format=torch.channels_last_3d)
    batches = torch.utils.data.DataLoader(Images(old), batch_size=4, num_workers=4)
    p = torch.cat([net(x.cuda()).softmax(1).cpu() for x in batches]).numpy()
    q = p[pd.Index(old.processed_path).get_indexer(m.processed_path)]
    s = sf[["p_CN", "p_MCI", "p_Dementia"]].values

    def labels(x):
        return pd.Index(["CN", "MCI", "AD"]).get_indexer(x.replace("Dementia", "AD"))

    y = labels(m.Group)
    assert np.array_equal(y, sf.y_true)

    def auc(y, p, w=None):
        return roc_auc_score(y, p, multi_class="ovr", average="macro", sample_weight=w)

    rows = []
    for name, target, prob in [
        ("archived_original", labels(old.Group), p),
        ("archived_subset", labels(m.Group_old), q),
        ("archived_revised", y, q),
        ("sfcn_revised", y, s),
    ]:
        rows.append(
            dict(
                setting=name,
                n=len(target),
                auroc=auc(target, prob),
                micro_auc=roc_auc_score(np.eye(3)[target], prob, average="micro"),
                micro_f1=(target == prob.argmax(1)).mean(),
            )
        )
    folder = OUT / "adni_test"
    pd.DataFrame(rows).to_csv(folder / "table1_audit.csv", index=False)
    print(pd.DataFrame(rows), flush=True)
    rng = np.random.default_rng(42)
    truth = np.eye(3)[labels(old.Group)]
    indices = rng.integers(0, len(old), size=(1000, len(old)))
    print(
        "Historical CI",
        np.percentile(
            [roc_auc_score(truth[i], p[i], average="micro") for i in indices], [2.5, 97.5]
        ),
    )
    draws = [auc(y, s, w) - auc(y, q, w) for w in cluster_draws(m.subject_id, 2000, 42)]
    print("paired AUROC difference", auc(y, s) - auc(y, q), np.percentile(draws, [2.5, 97.5]))


if __name__ == "__main__":
    main()
