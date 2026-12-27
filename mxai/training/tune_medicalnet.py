"""Stage two: compare frozen transfer to unfreezing the final residual stage."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from copy import deepcopy
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from mxai.models.medicalnet_vision import MedicalNet, describe
from mxai.training.train_medicalnet import (
    OUT,
    TASKS,
    METRICS,
    RELEASES,
    SCOPES,
    RECIPES,
    partition,
    inner,
    labels,
    fit,
    score,
    read_index,
)

HORIZONS = (24, 72)


def adapt(base, maps, model, tr, va, classes, params, steps, *, sfcn=False):
    torch.manual_seed(42)
    block = deepcopy(base).eval().requires_grad_(True)
    model = model.cuda()
    opt = torch.optim.AdamW(
        [dict(params=block.parameters(), lr=1e-5), dict(params=model.parameters(), lr=1e-4)],
        weight_decay=0.01,
        fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    ids = torch.tensor(tr.index.to_numpy(), device="cuda")
    y = labels(tr, classes).cuda()
    weights = torch.tensor(
        1 / tr.groupby("subject_id").session.transform("size").to_numpy(),
        device="cuda",
        dtype=torch.float32,
    )
    weights /= weights.mean()

    def forward(ix):
        h = maps[ix].contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", dtype=torch.float16):
            if sfcn:
                from mxai.models.sfcn_ukb import descriptors

                h = block[0](h)
                z = block[1](h)
            else:
                z = block(h)
        if sfcn:
            return model(descriptors(h.float(), z.float())[params["mode"]])
        return model(describe(h.float(), z.float(), params["mode"]))

    predictions = {}
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(tr), (32,), device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(
            forward(ids[idx]), y[idx], reduction="none", label_smoothing=params["smoothing"]
        )
        if params["participant"]:
            loss = loss * weights[idx]
        scaler.scale(loss.mean()).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step in HORIZONS and len(va):
            model.eval()
            with torch.no_grad():
                vs = torch.tensor(va.index.to_numpy(), device="cuda")
                p = torch.cat([forward(batch) for batch in vs.split(64)]).softmax(1).cpu().numpy()
                assert np.isfinite(p).all()
                predictions[step] = p
    return model.cpu(), block, predictions


def run(n, classes, scope, base, maps, d, *, output=None):
    task = "_".join(classes)
    sfcn = n == "sfcn"
    if sfcn:
        from mxai.models.sfcn_ukb import OUT as root

        prefix = n
    else:
        root, prefix = OUT, f"r{n}"
    folder = root / prefix / task
    out = folder / "optimized" if output is None else output / prefix / task
    out.mkdir(parents=True, exist_ok=True)
    tr, va = partition(d[d.Group.isin(classes)], scope)
    frozen = torch.load(folder / f"{scope}.pt", map_location="cpu", weights_only=True)
    params = frozen["params"]
    j = RECIPES.index(params)
    data = torch.from_numpy(np.load(root / f"{prefix}_{params['mode']}.npy", mmap_mode="c"))
    hist = pd.read_csv(folder / f"{scope}_search.csv")
    baseline = hist[(hist.recipe == j) & (hist.steps == frozen["steps"])].copy()
    baseline["finetune"] = 0
    rows = baseline.to_dict("records")
    for i, (a, b) in enumerate(inner(tr, scope)):
        model, _ = fit(data, a, b, classes, params, frozen["steps"], False, data.shape[1])
        _, _, probs = adapt(base, maps, model, a, b, classes, params, max(HORIZONS), sfcn=sfcn)
        for step, p in probs.items():
            rows.append(
                dict(
                    recipe=j,
                    steps=frozen["steps"],
                    inner=i,
                    finetune=step,
                    **score(labels(b, classes), p),
                )
            )
    hist = pd.DataFrame(rows)
    hist.to_csv(out / f"{scope}_search.csv", index=False)
    avg = hist.groupby("finetune")[METRICS].mean()
    avg["objective"] = avg[METRICS[:3]].mean(axis=1)
    best = int(avg.sort_values(["objective", "auroc"], ascending=False).index[0])
    frozen["finetune_steps"] = best
    result = dict(
        depth=n,
        task=task,
        scope=scope,
        recipe=j,
        steps=frozen["steps"],
        finetune=best,
        inner_score=avg.loc[best, "objective"],
        inner_auc=avg.loc[best, "auroc"],
    )
    if best:
        model, _ = fit(data, tr, va, classes, params, frozen["steps"], False, data.shape[1])
        model, block, probs = adapt(base, maps, model, tr, va, classes, params, best, sfcn=sfcn)
        frozen.update(
            projection=model[0].state_dict(),
            head=model[1].state_dict(),
            **{("tail" if sfcn else "layer4"): block.cpu().state_dict()},
        )
    if len(va):
        if best:
            p = probs[best]
            pred = va[["subject_id", "session", "Group", "fold"]].copy()
            pred["prediction"] = np.array(classes)[p.argmax(1)]
            for k, c in enumerate(classes):
                pred["p_" + c] = p[:, k]
        else:
            pred = pd.read_csv(folder / f"{scope}_predictions.csv")
            p = pred[["p_" + c for c in classes]].to_numpy()
        pred.to_csv(out / f"{scope}_predictions.csv", index=False)
        result.update(score(labels(va, classes), p))
    torch.save(frozen, out / f"{scope}.pt")
    (out / f"{scope}.json").write_text(json.dumps(result))
    print(n, task, scope, best, round(result["inner_score"], 4), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-search", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    d = read_index()
    bases = {
        n: MedicalNet(n).layer4.to(device="cuda", memory_format=torch.channels_last_3d)
        for n in RELEASES
    }
    maps = {n: torch.from_numpy(np.load(OUT / f"r{n}_layer3.npy")).cuda() for n in RELEASES}
    results = []
    for classes in TASKS:
        for scope in SCOPES:
            for n in RELEASES:
                meta = OUT / f"r{n}" / "_".join(classes) / "optimized" / f"{scope}.json"
                source = meta.parent.parent / f"{scope}.pt"
                if args.wait_for_search:
                    for _ in range(600):
                        if source.exists():
                            time.sleep(0.25)
                            break
                        time.sleep(1)
                if (
                    args.resume
                    and meta.exists()
                    and meta.with_suffix(".pt").exists()
                    and meta.stat().st_mtime_ns > source.stat().st_mtime_ns
                ):
                    result = json.loads(meta.read_text())
                else:
                    result = run(n, classes, scope, bases[n], maps[n], d)
                results.append(result)
    full = pd.DataFrame(results)
    full.to_csv(OUT / "optimized.csv", index=False)
    chosen = full.sort_values(["inner_score", "inner_auc"], ascending=False).drop_duplicates(
        ["task", "scope"]
    )
    chosen.to_csv(OUT / "backbone_choices.csv", index=False)
    outer = full[full.scope.str.startswith("fold_")]
    auto = chosen[chosen.scope.str.startswith("fold_")].assign(depth="selected")
    g = pd.concat([outer, auto]).groupby(["task", "depth"])[METRICS]
    g.mean().to_csv(OUT / "optimized_means.csv")
    g.std().to_csv(OUT / "optimized_sd.csv")
    print(g.mean())


if __name__ == "__main__":
    main()
