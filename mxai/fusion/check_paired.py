"""Check checkpoint reload, mask semantics and raw MRI parity on validation data."""

import torch
import pandas as pd
from mxai.models.clinical_encoder import TASKS
from mxai.data.foundation_data import FoundationDataset
from mxai.fusion.paired_fusion import load_paired, OUT


def check(classes):
    folder = OUT / "_".join(classes)
    model = load_paired(classes, "fold_0").cuda()
    val = FoundationDataset.for_clinical("val", classes=classes, scope="fold_0")
    x, t, _ = val[0]
    x, t = x[None].cuda(), t[None].cuda()
    pred = pd.read_csv(folder / "fold_0_predictions.csv").set_index("session")
    expected = pred.loc[val.df.session.iloc[0], ["p_" + k for k in classes]].to_numpy(
        dtype="float32"
    )
    with torch.no_grad():
        p = model(x, t).softmax(1)[0]
        torch.testing.assert_close(p.cpu(), torch.tensor(expected), atol=0.003, rtol=0.0)
        v, c = model.vision.encoder(x), model.clinical.encoder(t)
        torch.testing.assert_close(
            model(tabular=t), model.fuse(v * float("nan"), c, torch.tensor([[0, 1]]))
        )
        torch.testing.assert_close(
            model(image=x), model.fuse(v, c * float("nan"), torch.tensor([[1, 0]]))
        )
        try:
            model.fuse(v, c, torch.zeros(1, 2))
        except ValueError:
            pass
        else:
            raise AssertionError("Empty mask accepted")
    model.train()
    assert not model.vision.training and not model.clinical.training
    masks = []
    handle = model.joint.register_forward_pre_hook(lambda mod, args: masks.append(args[0][:, -2:]))
    model.fuse(v.expand(128, -1), c.expand(128, -1), modality_dropout=1.0).sum().backward()
    handle.remove()
    assert (masks[0].sum(1) == 1).all() and masks[0].any(0).all()
    assert all(
        (param.grad is not None) == name.startswith("joint.")
        for name, param in model.named_parameters()
    )
    print(classes, "OK")


if __name__ == "__main__":
    torch.set_num_threads(3)
    for task in TASKS:
        check(task)
