"""ADNI-only, fixed recipe for complete-pair supervised pretraining."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from mxai.models.clinical_encoder import FEATURES, TASKS, ROOT, OUT as CLINICAL
from mxai.models.sfcn_ukb import OUT as MRI, descriptors
from mxai.training.train_medicalnet import read_index, partition, score, SCOPES, METRICS
from mxai.fusion.paired_fusion import PairedFusion, OUT

STEPS = 100


@torch.no_grad()
def encode(model, maps, d):
    enc = model.vision.encoder
    chunks = []
    for ids in torch.as_tensor(d.index.to_numpy(), device="cuda").split(32):
        with torch.autocast("cuda", dtype=torch.float16):
            h = enc.backbone.feature_extractor[4](
                maps[ids].contiguous(memory_format=torch.channels_last_3d)
            )
            z = enc.backbone.feature_extractor[5](h)
        chunks.append(enc.projection(descriptors(h.float(), z.float())[enc.projection.mode]).cpu())
    return torch.cat(chunks), model.clinical.encoder(torch.tensor(d[FEATURES].to_numpy("float32")))


def run(d, maps, classes, scope):
    task = "_".join(classes)
    folder = OUT / task
    folder.mkdir(parents=True, exist_ok=True)
    tr, va = partition(d[d.Group.isin(classes)], scope)
    assert set(tr.subject_id).isdisjoint(va.subject_id)
    sessions = sorted(tr.session)
    torch.manual_seed(42)
    model = PairedFusion(classes, scope, sessions)
    model.vision.cuda()
    pair = pd.concat([tr, va])
    v, c = encode(model, maps, pair)
    model.cpu()
    y = torch.tensor(pd.Index(classes).get_indexer(pair.Group))
    n = len(tr)
    w = torch.tensor(
        1 / tr.groupby("subject_id").session.transform("size").to_numpy(), dtype=torch.float32
    )
    w /= w.mean()
    opt = torch.optim.AdamW(model.joint.parameters(), lr=0.001, weight_decay=0.01)
    torch.manual_seed(42)
    model.train()
    for _ in range(STEPS):
        ix = torch.randint(n, (64,))
        logits = model.fuse(v[ix], c[ix])
        loss = F.cross_entropy(logits, y[ix], reduction="none")
        opt.zero_grad()
        (loss * w[ix]).mean().backward()
        opt.step()
    model.eval()
    row = dict(task=task, scope=scope, train=n, validation=len(va))
    with torch.no_grad():
        if len(va):
            table = va[["subject_id", "session", "Group", "fold"]].copy()
            for name, branch, x, path in [
                ("vision", model.vision, v, MRI / "sfcn" / task / "optimized"),
                ("clinical", model.clinical, c, CLINICAL / task),
            ]:
                logits = branch.head(x[n:])
                ref = (
                    pd.read_csv(path / f"{scope}_predictions.csv")
                    .set_index("session")
                    .loc[va.session]
                )
                expected = ref[["p_" + k for k in classes]].to_numpy()
                np.testing.assert_allclose(logits.softmax(1).numpy(), expected, atol=0.002)
                for j, k in enumerate(classes):
                    table[f"{name}_logit_{k}"] = logits[:, j].numpy()
            p = model.fuse(v[n:], c[n:]).softmax(1).numpy()
            row.update(score(y[n:], p))
            for j, k in enumerate(classes):
                table["p_" + k] = p[:, j]
            table.to_csv(folder / f"{scope}_predictions.csv", index=False)
        assert torch.isfinite(model.fuse(v, c)).all()
    torch.save(
        dict(
            classes=classes,
            scope=scope,
            sessions=sessions,
            features=FEATURES,
            steps=STEPS,
            seed=42,
            modality_dropout=0.0,
            state=model.state_dict(),
        ),
        folder / f"{scope}.pt",
    )
    torch.save(
        dict(session=pair.session.tolist(), train_size=n, vision=v, clinical=c, y=y),
        folder / f"{scope}_embeddings.pt",
    )
    print(row, flush=True)
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    d = read_index(MRI)
    raw = pd.read_csv(ROOT / "manifest.csv").set_index("session").loc[d.session]
    assert set(raw.cohort) == {"ADNI"} and d.session.is_unique
    d[FEATURES] = raw[FEATURES].to_numpy()
    maps = torch.from_numpy(np.load(MRI / "stem.npy")).cuda()
    assert len(maps) == len(d)
    rows = [run(d, maps, classes, scope) for classes in TASKS for scope in SCOPES]
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)
    means = scores[scores.scope.str.startswith("fold_")].groupby("task")[METRICS].mean()
    means.to_csv(OUT / "means.csv")
    print(means)
