"""Descriptive replay of the original three-way checkpoint on validation only."""

from mxai.training.reference_vision import dense
from mxai.training.cache_medicalnet import Images
from mxai.training.train_medicalnet import ROOT, TASKS, labels, score
from mxai.models.sfcn_ukb import OUT
import torch
import pandas as pd


@torch.no_grad()
def main():
    tr = pd.read_csv(OUT.parents[1] / "train_split.csv")
    assert tr.Group.unique().tolist() == ["CN", "MCI", "AD"]
    d = pd.read_csv(ROOT / "manifest.csv")
    va = d[d.fold.ge(0) & d.split.eq("val")]
    assert len(va) == 225 and set(va.subject_id).isdisjoint(tr.PTID)
    model = dense()
    model.load_state_dict(
        torch.load("savedmodels/small3dcnn.pth", weights_only=True, map_location="cpu")
    )
    model.eval().cuda().to(memory_format=torch.channels_last_3d)
    loader = torch.utils.data.DataLoader(Images(va), batch_size=4, num_workers=3)
    p = torch.cat([model(x.cuda()).softmax(1).cpu() for x in loader]).numpy()
    row = score(labels(va, TASKS[0]), p)
    print(row)
    pd.DataFrame([row]).to_csv(OUT / "archived_validation.csv", index=False)


if __name__ == "__main__":
    main()
