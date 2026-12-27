"""Cache frozen fold-specific DenseNet embeddings using the audited development index."""

import os
import numpy as np
import pandas as pd
import torch
from mxai.training.tune_dense import images, OUT as MRI, read_index, TASKS
from mxai.models.medicalnet_vision import load_vision
from mxai.fusion.paired_fusion import OUT as BASE

OUT = BASE.parent / "modality_dropout"


@torch.inference_mode()
def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    d = read_index(MRI).reset_index(names="pos").set_index("session")
    for classes in TASKS:
        task = "_".join(classes)
        folder = OUT / "cache" / task
        folder.mkdir(parents=True, exist_ok=True)
        for scope in [f"fold_{i}" for i in range(5)] + ["development"]:
            path = folder / f"{scope}.pt"
            if path.exists():
                continue
            b = torch.load(BASE / task / f"{scope}_embeddings.pt", weights_only=True)
            n = b["train_size"]
            rows = d.loc[b["session"]]
            assert rows.index.is_unique and set(rows.subject_id.iloc[:n]).isdisjoint(
                rows.subject_id.iloc[n:]
            )
            model = (
                load_vision("dense_tuned", classes, scope, training_sessions=rows.index[:n])
                .to(device="cuda", memory_format=torch.channels_last_3d)
                .eval()
            )
            size = model.encoder.resolution
            x = images(size)
            chunks = []
            for ix in torch.tensor(rows.pos.values).split({64: 16, 96: 8, 128: 4}[size]):
                chunks.append(model.encoder(x[ix].cuda().float()))
            v = torch.cat(chunks)
            logits = model.head(v)
            if n < len(rows):
                ref = (
                    pd.read_csv(MRI / "dense_tuned" / task / f"{scope}_predictions.csv")
                    .set_index("session")
                    .loc[rows.index[n:]]
                )
                p = ref[["p_" + k for k in classes]].values
                delta = np.abs(logits[n:].softmax(1).cpu().numpy() - p).max()
                print(task, scope, size, delta, flush=True)
                assert delta < 0.003
            assert torch.isfinite(v).all()
            torch.save(
                dict(vision=v.cpu(), logits=logits.cpu(), session=b["session"]),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
            print(task, scope, "saved", flush=True)


if __name__ == "__main__":
    main()
