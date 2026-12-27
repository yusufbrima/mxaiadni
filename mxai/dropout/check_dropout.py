"""Regression tests of dropout masking, backward passes and model selection artifacts."""

import itertools
import sys
import pandas as pd
import torch
from mxai.dropout.dropout_train import (
    DropHead,
    ARCHS,
    candidates,
    OUT,
    DROPS,
    TASK_NAMES,
    BACKBONES,
)


def unit():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    args = [torch.randn(256, i) for i in [128, 64, 3, 3]]
    for kind in ARCHS:
        head = DropHead(3, candidates(kind)[0])
        seen = []
        final = head.net if kind == "baseline" else head.net.head
        h = final.register_forward_pre_hook(lambda module, x: seen.append(x[0][:, -2:].clone()))
        head.train()
        logits = head(*args, missing=(0.25, 0.25))
        loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(logits)) % 3)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
        assert seen[0].unique(dim=0).shape == (3, 2) and seen[0].sum(1).min() == 1
        h.remove()
        head.eval()
        for key, cols in [("vision", [1, 3]), ("clinical", [0, 2])]:
            perturbed = list(args)
            for col in cols:
                perturbed[col] = torch.randn_like(args[col]) * 20
            pred = head(*args, condition=key)
            torch.testing.assert_close(pred, head(*perturbed, condition=key))
            assert torch.isfinite(pred).all()
        print(kind, "backpropagation and masks OK")


def artifacts():
    folds = pd.read_csv(OUT / "folds.csv")
    key = ["backbone", "task", "arch", "schedule", "fold", "condition"]
    assert not folds.duplicated(key).any() and len(folds) == 5760
    paths = list(OUT.glob("*/*/*/trial_*.json"))
    assert len(paths) == 1208
    for b, t, a in itertools.product(BACKBONES, TASK_NAMES, ARCHS):
        folder = OUT / b / t / a
        states = [torch.load(folder / f"C{i}.pt", weights_only=True) for i in range(1, 9)]
        base = states[0]
        for i, s in enumerate(states):
            assert s["config"] == base["config"] and s["drop"] == DROPS[i]
            if i:
                assert any(not torch.equal(v, base["head"][k]) for k, v in s["head"].items())
        relevant = folds[
            (folds.task == t)
            & (folds.arch == a)
            & (folds.backbone == b)
            & (folds.condition == "both")
        ]
        for key, label in [("masked_mri", "p_mri"), ("masked_clinical", "p_clinical")]:
            assert ((relevant[key] / relevant.draws - relevant[label]).abs() < 0.065).all()
    print("384 head checkpoints and 5760 development scores verified")


if __name__ == "__main__":
    unit()
    if "--artifacts" in sys.argv:
        artifacts()
