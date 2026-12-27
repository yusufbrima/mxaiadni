"""Evaluate each locked head on complete pairs and both missing-input conditions."""

import os
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from mxai.dropout.dropout_train import (
    OUT,
    ARCHS,
    TASK_NAMES,
    BACKBONES,
    CONDITIONS,
    DROPS,
    DropHead,
    score,
)
from mxai.fusion.fusion_stats import auc_draws

COHORTS = ["ADNI", "OASIS3", "MIRIAD", "MIRIAD_longitudinal"]


def matched_auc(y, p, weights):
    # Binary score() uses class 1 only. Reconstruct its complement in float64
    # so float32 softmax rounding cannot break a tie in the other column.
    if p.shape[1] == 2:
        positive = p[:, 1].astype(np.float64)
        p = np.column_stack([1.0 - positive, positive])
    return auc_draws(y, p, weights)


def interval(a):
    l, h = np.nanpercentile(a[1:], [2.5, 97.5])
    return (a[0], l, h)


@torch.no_grad()
def run(spec):
    cohort, task, backbone, arch = spec
    key = "-".join(spec)
    out = OUT / "metrics" / (key + ".csv")
    if out.exists():
        return
    folder = OUT / backbone / task / arch
    z = torch.load(
        OUT / "evaluation_cache" / cohort.split("_")[0] / (task + ".pt"), weights_only=True
    )
    keep = (
        torch.tensor(z["baseline"])
        if cohort == "MIRIAD"
        else torch.ones(len(z["ids"]), dtype=torch.bool)
    )
    v, c, vl, cl, dv, dl = [x[keep] for x in z["xs"]]
    if backbone == "dense":
        v, vl = dv, dl
    session = np.array(z["session"])[keep.numpy()]
    ids, g = np.unique(np.array(z["ids"])[keep.numpy()], return_inverse=True)
    n = len(ids)
    y = z["y"][keep]
    counts = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=2000)
    weights = np.vstack([np.ones(len(y)), counts[:, g]])
    refs = {
        k: matched_auc(y.numpy(), h.softmax(1).numpy(), weights)
        for k, h in [("vision", vl), ("clinical", cl)]
    }
    control = {}
    rows = []
    pred = dict(session=session)
    for i, drop in enumerate(DROPS):
        label = f"C{i + 1}"
        state = torch.load(folder / (label + ".pt"), weights_only=True)
        cfg = state["config"]
        assert (cfg["kind"], state["drop"], state["task"], state["backbone"]) == (
            arch,
            drop,
            task,
            backbone,
        )
        model = DropHead(vl.size(1), cfg)
        model.load_state_dict(state["head"])
        model.eval()
        for cond in CONDITIONS:
            xs = [v, c, vl, cl]
            expected = model(*xs, condition=cond)
            if cond != "both":
                for j in [0, 2] if cond == "clinical" else [1, 3]:
                    xs[j] = torch.full_like(xs[j], float("nan"))
            logits = model(*xs, condition=cond)
            torch.testing.assert_close(logits, expected)
            p = logits.softmax(1).numpy()
            assert np.isfinite(p).all()
            pred[label + "_" + cond] = p
            a = matched_auc(y.numpy(), p, weights)
            if i == 0:
                control[cond] = a
            auc, lo, hi = interval(a)
            delta, dlow, dhigh = interval(a - control[cond])
            metrics = score(y, p)
            assert np.isclose(metrics["auroc"], auc, atol=1e-10, rtol=1e-10), (
                spec,
                label,
                cond,
                metrics["auroc"],
                auc,
            )
            err = p.max(1) - (p.argmax(1) == y.numpy())
            bins = np.minimum((p.max(1) * 10).astype(int), 9)
            row = dict(
                cohort=cohort,
                task=task,
                backbone=backbone,
                arch=arch,
                schedule=label,
                condition=cond,
                participants=n,
                visits=len(y),
                **metrics,
                low=lo,
                high=hi,
                delta=delta,
                delta_low=dlow,
                delta_high=dhigh,
                valid=int(np.isfinite(a[1:]).sum()),
                nll=log_loss(y.numpy(), p.astype(float) / p.astype(float).sum(1, keepdims=True)),
                brier=np.mean(((p - np.eye(p.shape[1])[y.numpy()]) ** 2).sum(1)),
                ece=abs(np.bincount(bins, weights=err)).sum() / len(y),
            )
            if cond != "both":
                row["unimodal"] = refs[cond][0]
                row["vs_unimodal"], row["vs_low"], row["vs_high"] = interval(a - refs[cond])
            rows.append(row)
    np.savez_compressed(OUT / "predictions" / (key + ".npz"), **pred)
    pd.DataFrame(rows).to_csv(out.with_suffix(".tmp"), index=False)
    out.with_suffix(".tmp").replace(out)
    print("Evaluated", key, flush=True)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    lock = OUT / "lock.json"
    for path, digest in json.loads(lock.read_text()).items():
        with open(path, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    for name in ["predictions", "metrics"]:
        (OUT / name).mkdir(exist_ok=True)
    stamp = OUT / "metrics" / "lock.sha256"
    signature = hashlib.sha256(lock.read_bytes()).hexdigest()
    if stamp.exists():
        assert stamp.read_text() == signature
    stamp.write_text(signature)
    specs = [
        s
        for s in product(COHORTS, TASK_NAMES, BACKBONES, ARCHS)
        if not s[0].startswith("MIRIAD") or s[1] == "CN_Dementia"
    ]
    with ProcessPoolExecutor(max_workers=7) as pool:
        list(pool.map(run, specs))
    results = pd.concat(pd.read_csv(p) for p in sorted((OUT / "metrics").glob("*.csv")))
    assert len(results) == 2880 and results.auroc.notna().all()
    chosen = pd.read_csv(OUT / "chosen.csv")[["task", "backbone", "arch", "schedule"]]
    results = results.merge(chosen.assign(selected=True), how="left", validate="many_to_one")
    results["selected"] = results.selected.eq(True)
    assert results.selected.sum() == 360
    results.to_csv(OUT / "results.csv", index=False)
    results[results.selected].to_csv(OUT / "selected_results.csv", index=False)
    print("Complete", len(results), "condition scores", flush=True)


if __name__ == "__main__":
    main()
