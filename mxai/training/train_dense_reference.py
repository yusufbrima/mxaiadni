"""Fixed multiclass DenseNet reference. Store pooled representations per split."""

from mxai.training.train_medicalnet import SCOPES, partition, labels, TASKS, ROOT
from mxai.models.sfcn_ukb import OUT
import numpy as np
import pandas as pd
import torch
from torch import nn
from mxai.training.reference_vision import dense


def main():
    d = pd.read_csv(OUT / "index.csv")
    m = pd.read_csv(ROOT / "manifest.csv")
    pd.testing.assert_frame_equal(d, m.loc[m.fold.ge(0), d.columns].reset_index(drop=True))
    x = torch.from_numpy(np.load(OUT / "dense_inputs.npy")).cuda()
    y = labels(d, TASKS[0]).cuda()
    folder = OUT / "dense121"
    folder.mkdir(exist_ok=True)
    for scope in SCOPES:
        tr, va = partition(d, scope)
        assert set(tr.subject_id).isdisjoint(va.subject_id)
        torch.manual_seed(42)
        model = dense().to(device="cuda", memory_format=torch.channels_last_3d)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001, fused=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
        weight = 0.01 / (1 - 0.99 ** y[tr.index.values].bincount().float())
        for epoch in range(20):
            ids = tr.sample(frac=1, random_state=42 + epoch).drop_duplicates("subject_id").index
            for batch in torch.as_tensor(ids.values, device="cuda").split(32):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = nn.functional.cross_entropy(model(x[batch].float()), y[batch], weight)
                loss.backward()
                opt.step()
            scheduler.step()
            print(scope, epoch, loss.item(), flush=True)
        torch.save(
            dict(state=model.state_dict(), sessions=sorted(tr.session)), folder / f"{scope}.pt"
        )
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = torch.cat(
                [model.class_layers[:-1](model.features(b.float())).float() for b in x.split(32)]
            )
            logits = model.class_layers.out(features).float()
        assert torch.isfinite(logits).all()
        np.save(folder / f"{scope}.npy", features.cpu().numpy())
        np.save(folder / f"{scope}_native.npy", logits.softmax(1).cpu().numpy())


if __name__ == "__main__":
    main()
