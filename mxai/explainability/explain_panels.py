"""Generate matched individual illustrations from the locked study checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from mxai.explainability.explain_setup import OUT, REV, frame, read

C = ["CN", "MCI", "Dementia"]
T = "_".join(C)
D = OUT / "panels"
SELECTED = OUT / "pilot_order_panels"
A = ["vision", "concat", "attention"]
H = ["ADNI", "OASIS3"]


def cases(h: str, classes: list[str] | None = None) -> pd.DataFrame:
    """Choose by fixed pilot position only, independent of model outputs."""
    pilot = pd.read_csv(OUT / "spatial_sample.csv")
    cohort = pilot[pilot.cohort == h]
    # Prior ADNI illustrations used positions 1 and 4 for MCI, 1 and 2 for dementia.
    # Take the first unused position in each group. Other groups keep their first case.
    position = {("ADNI", "MCI"): 2, ("ADNI", "Dementia"): 3}
    chosen = [
        cohort[cohort.Group == group].iloc[position.get((h, group), 1) - 1]
        for group in classes or labels(h)
    ]
    return pd.DataFrame(chosen).set_index("Group")


def shap7(
    fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, m: torch.Tensor
) -> torch.Tensor:
    """Compute exact Shapley contributions by visit, clinical feature and output over 128 subsets."""
    ids = torch.arange(128, device=x.device)
    bit = 2 ** torch.arange(7, device=x.device)
    bits = (ids[:, None] & bit) > 0
    val = fn(torch.where(bits[None], x[:, None], m).reshape(-1, 7)).reshape(len(x), 128, -1)
    weights = torch.tensor([1 / (7 * math.comb(6, i)) for i in range(7)], device=x.device)
    out = []
    for j in range(7):
        i = ids[~bits[:, j]]
        out.append(
            ((val[:, i + bit[j]] - val[:, i]) * weights[bits[i].sum(1)][None, :, None]).sum(1)
        )
    s = torch.stack(out, 1)
    torch.testing.assert_close(s.sum(1), val[:, -1] - val[:, 0], atol=2e-5, rtol=1e-5)
    return s


def labels(h: str) -> list[str]:
    """Use the binary diagnosis order for MIRIAD and the three-class order elsewhere."""
    return ["CN", "Dementia"] if h == "MIRIAD" else C


def vision_choice(h: str) -> tuple[str, dict[str, float]]:
    """Choose the observed cohort AUROC leader for illustration only and retain both scores."""
    t = "_".join(labels(h))
    root = REV / "fusion_study"
    # This retrospective choice affects the illustrated MRI examples only.
    candidates = {}
    for model, source in [
        ("sfcn", root),
        ("dense", root / "dense_late" if h == "MIRIAD" else root),
    ]:
        d = pd.read_csv(source / "statistics.csv")
        row = d[
            (d.cohort == h) & (d.task == t) & (d.model == ("vision" if model == "sfcn" else model))
        ]
        assert len(row) == 1
        candidates[model] = row.auroc.iloc[0]
    return max(candidates, key=candidates.get), candidates


def to_grid(a: torch.Tensor, sfcn: bool) -> torch.Tensor:
    """Reverse SFCN orientation and padding when needed, then interpolate to the common grid."""
    if sfcn:
        a = F.interpolate(a, size=(160, 192, 160), mode="trilinear", align_corners=False)
        a = a[:, :, 3:156, 1:190, :159].flip(2).transpose(2, 4)
    return F.interpolate(a, size=(128,) * 3, mode="trilinear", align_corners=False)


FusionPredictor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _fusion_predictor(net: torch.nn.Module, head: torch.nn.Module) -> FusionPredictor:
    """Bind a frozen fusion head to the two unimodal classifiers it was trained with."""

    def predict(vision: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        """Score a batch of paired embeddings."""
        return head(vision, clinical, net.vision.head(vision), net.clinical.head(clinical))

    return predict


def _clinical_shap(
    net: torch.nn.Module,
    fused: FusionPredictor,
    vision: torch.Tensor,
    clinical: torch.Tensor,
    target: int,
) -> np.ndarray:
    """Hold the scan fixed across all clinical subsets for the predicted class."""
    encoder = net.clinical.encoder
    return (
        shap7(lambda t: fused(vision.expand(len(t), -1), encoder(t)), clinical, encoder.median)[
            0, :, target
        ]
        .cpu()
        .numpy()
    )


def _masked_embeddings(
    enc: torch.nn.Module,
    x: torch.Tensor,
    a: torch.Tensor,
    sfcn: bool,
    masked_features: dict[bytes, torch.Tensor],
) -> torch.Tensor:
    """Share Score-CAM passes only for matching inputs, activations, device and weights."""
    dims = (2, 3, 4)
    device = x.device
    digest = hashlib.sha256(a.cpu().numpy().tobytes())
    for param in enc.state_dict().values():
        digest.update(param.cpu().numpy().tobytes())
    digest.update(x.detach().cpu().numpy().tobytes())
    digest.update(device.type.encode())
    key = digest.digest()
    if key not in masked_features:
        # Checkpoint the expensive masked passes locally, never in a public archive.
        cache = OUT / "private_masked_embeddings" / digest.hexdigest()
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        chunks = []
        for j, chunk in enumerate(a[0, :, None].split(4 if device.type == "cpu" else 8)):
            file = cache / f"{j}.npy"
            if file.exists():
                chunks.append(torch.from_numpy(np.load(file)).to(device))
                continue
            mask = to_grid(chunk, sfcn)
            mask -= mask.amin(dims, keepdim=True)
            mask /= mask.amax(dims, keepdim=True).clamp_min(1e-9)
            chunks.append(enc(x * mask))
            temp = file.with_suffix(".tmp.npy")
            np.save(temp, chunks[-1].cpu().numpy())
            temp.replace(file)
            if j % 32 == 0:
                print("Score-CAM mask batch", j, flush=True)
        masked_features[key] = torch.cat(chunks)
    return masked_features[key]


def run(check_only: bool = False) -> None:
    """Cache aligned MRI maps and predicted-class clinical contributions for selected cases."""
    from mxai.dropout.dropout_train import DropHead
    from mxai.explainability.category_models import WIN
    from mxai.explainability.explain_coalitions import branches, leader
    from mxai.intermediate.intermediate_train import FEATURES, PRIOR, load, restore, sha
    from mxai.intermediate.intermediate_train import OUT as MODELS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT / "pilot_order_panels"
    # The three complete-input heads share a frozen image encoder for the three-class task.
    masked_features = {}

    f = frame()

    for h in [*H, "MIRIAD"]:
        selected = cases(h)
        C = labels(h)
        T = "_".join(C)
        for arch in A:
            sel = WIN.loc[T, arch]
            b = vision_choice(h)[0] if arch == "vision" else sel.backbone
            sfcn = b == "sfcn"
            # Reuse the unchanged scans if available. On a fresh run compute missing maps.
            pending = []
            for label, row in selected.iterrows():
                dest = SELECTED / f"{h}_{arch}_{label}.npz"
                original = OUT / "cohort_panels" / dest.name
                unchanged = h != "ADNI" or label == "CN"
                if unchanged and not dest.exists() and original.exists() and not check_only:
                    shutil.copyfile(original, dest)
                if dest.exists():
                    with np.load(dest) as saved:
                        if (
                            saved["session"] != row.session
                            or saved["backbone"] != b
                            or saved["schedule"] != sel.schedule
                        ):
                            raise ValueError(f"Stale illustration cache: {dest.name}")
                    if not check_only or unchanged:
                        continue
                elif check_only:
                    raise FileNotFoundError(dest)
                pending.append((label, row, dest))
            if not pending:
                continue
            if arch == "vision":
                net = branches(b, C, leader(b, T), device=device)[1].vision
            elif sel.schedule == "adapted":
                path = MODELS / "models" / b / T / (arch + ".pt")
                assert sha(path) == json.loads((MODELS / "lock.json").read_text())[str(path)]
                net = restore(path).to(device)
                fused = net.fused
            else:
                assert b == "dense" and sel.schedule in ["C5", "C6"]
                net = branches(b, C, arch, device=device)[1]
                path = PRIOR / b / T / arch / (sel.schedule + ".pt")
                assert sha(path) == json.loads((PRIOR / "lock.json").read_text())[str(path)]
                state = load(path)
                head = DropHead(3, state["config"])
                head.load_state_dict(state["head"])
                head.to(device).eval().requires_grad_(False)

                fused = _fusion_predictor(net, head)

            net.requires_grad_(False).eval()
            enc = net.encoder if arch == "vision" else net.vision.encoder
            for label, s, dest in pending:
                x = torch.as_tensor(read(s.processed_path), device=device)[
                    None, None
                ].requires_grad_()
                c = torch.tensor(f.loc[s.session, FEATURES].to_numpy("float32"), device=device)[
                    None
                ]
                layer = enc.backbone.feature_extractor[5] if sfcn else enc.backbone.denseblock4
                acts = []
                handle = layer.register_forward_hook(lambda _m, _i, out, buf=acts: buf.append(out))
                try:
                    y = net(x)[0] if arch == "vision" else fused(enc(x), net.clinical.encoder(c))[0]
                finally:
                    handle.remove()
                k = int(y.argmax())
                p = y.detach().softmax(0).cpu().numpy()
                if arch == "vision":
                    source = pd.read_csv(REV / "fusion_study" / h / (T + ".csv")).set_index(
                        "session"
                    )
                    prefix = "vision" if sfcn else "dense"
                    q = source.loc[s.session, [prefix + "__" + name for name in C]].to_numpy(float)
                else:
                    root = MODELS if sel.schedule == "adapted" else PRIOR
                    column = "p" if sel.schedule == "adapted" else sel.schedule + "_both"
                    with np.load(root / "predictions" / f"{h}-{T}-{b}-{arch}.npz") as pred:
                        q = pred[column][pred["session"] == s.session][0]
                print(
                    h, arch, label, C[k], C[q.argmax()], "max delta", abs(p - q).max(), flush=True
                )
                # Check classes exactly despite mixed-precision GPU versus CPU evaluation.
                assert k == q.argmax()
                if check_only:
                    with np.load(dest) as saved:
                        np.testing.assert_allclose(saved["p"], p, atol=1e-5)
                    continue
                a = acts[0]
                (g,) = torch.autograd.grad(y[k], a)
                a, g = a.detach().float(), g.float()
                dims = (2, 3, 4)
                alpha = g.square() / (2 * g.square() + a.sum(dims, keepdim=True) * g.pow(3) + 1e-6)
                w = (alpha * g.relu()).sum(dims, keepdim=True)
                grad = (w * a).sum(1, keepdim=True).relu()
                with torch.no_grad():
                    sh = []
                    if arch != "vision":
                        sh = _clinical_shap(net, fused, enc(x), c, k)
                    vectors = _masked_embeddings(enc, x, a, sfcn, masked_features)
                    logits = (
                        net.head(vectors)
                        if arch == "vision"
                        else fused(vectors, net.clinical.encoder(c.expand(len(vectors), -1)))
                    )
                    score = (logits[:, k].softmax(0)[:, None, None, None] * a[0]).sum(0).relu()
                    np.savez(
                        dest,
                        session=s.session,
                        image_hash=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest(),
                        clinical_hash=hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest(),
                        p=p,
                        sh=sh,
                        backbone=b,
                        schedule=sel.schedule,
                        grad=grad.cpu().numpy().squeeze(),
                        score=score.cpu().numpy(),
                    )
                    print(h, arch, label, "done", grad.max().item(), score.max().item())


if __name__ == "__main__":
    run()
