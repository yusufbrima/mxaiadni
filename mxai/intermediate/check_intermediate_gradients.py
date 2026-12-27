"""Smoke test for later attribution work. This does not validate a saliency map."""

import torch
import pandas as pd
import SimpleITK as sitk
from mxai.intermediate.intermediate_train import ROOT, OUT, FEATURES, restore, BACKBONES


def main():
    torch.set_num_threads(1)
    visits = pd.read_csv(ROOT / "manifest.csv")
    row = (
        visits[visits.split.eq("train") & visits.cohort.eq("ADNI")].dropna(subset=FEATURES).iloc[0]
    )
    image = sitk.GetArrayFromImage(sitk.ReadImage(row.processed_path, sitk.sitkFloat32))
    x = torch.tensor(image[None, None], device="cuda", requires_grad=True)
    c = torch.tensor(
        row[FEATURES].to_numpy(dtype="float32")[None], device="cuda", requires_grad=True
    )
    selected = pd.read_csv(OUT / "selected.csv")
    task = "CN_MCI_Dementia"
    for b in BACKBONES:
        choices = selected[(selected.backbone == b) & (selected.task == task)]
        a = choices.loc[choices.auroc.idxmax(), "arch"]
        net = restore(OUT / "models" / b / task / (a + ".pt")).cuda().eval()
        scores = net(x, c)
        gx, gc = torch.autograd.grad(scores[0, 2] - scores[0, 0], (x, c))
        for g in [gx, gc]:
            assert torch.isfinite(g).all() and g.abs().max() > 0
        print(b, a, "finite nonzero MRI and clinical input gradients", flush=True)


if __name__ == "__main__":
    main()
