"""Frozen ADNI paired feature ablation and NACC transfer, three-class task."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from mxai.dropout.dropout_eval import interval, matched_auc
from mxai.intermediate.intermediate_features import Scans
from mxai.intermediate.intermediate_train import (
    ARCHS,
    FEATURES,
    OUT,
    ROOT,
    describe,
    load,
    load_vision,
    restore,
    sha,
    trunk_of,
)

ROOT_N = Path(os.environ.get("NACC_EVALUATION", "/mnt/adni/NACC/202609/evaluation"))
DEST = ROOT_N / "transfer"
CLASSES = ("CN", "MCI", "Dementia")
TASK = "_".join(CLASSES)
MISSING = {
    "seven": [],
    "no_MMSE": ["MMSE"],
    "no_Digit": ["DIGITSCOR"],
    "five": ["MMSE", "DIGITSCOR"],
}
assert FEATURES == ["AGE", "PTEDUCAT", "APOE4", "Female", "MMSE", "DIGITSCOR", "TRABSCOR"]


def inputs(d, condition):
    x = torch.tensor(d[FEATURES].to_numpy("float32"), device="cuda")
    for name in MISSING[condition]:
        x[:, FEATURES.index(name)] = torch.nan
    return x


def summarize(d, pred, cohort):
    ids, g = np.unique(d.subject_id, return_inverse=True)
    y = pd.Index(CLASSES).get_indexer(d.Group)
    assert set(y) == {0, 1, 2}
    n = len(ids)
    rng = np.random.default_rng(42 if cohort == "ADNI" else 43)
    w = np.vstack([np.ones(len(y)), rng.multinomial(n, np.ones(n) / n, size=1000)[:, g]])
    rows = []
    draws = {}
    for name, p in pred.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
        a = matched_auc(y, p, w)
        assert abs(a[0] - roc_auc_score(y, p, multi_class="ovr")) < 1e-6
        draws[name] = a
        v, low, high = interval(a)
        label = p.argmax(1)
        rows.append(
            dict(
                model=name,
                cohort=cohort,
                scans=len(y),
                participants=n,
                auc=v,
                low=low,
                high=high,
                accuracy=(label == y).mean(),
                balanced_accuracy=balanced_accuracy_score(y, label),
                macro_f1=f1_score(y, label, average="macro"),
            )
        )
    np.savez_compressed(DEST / f"{cohort}_draws.npz", **draws)
    pd.DataFrame(rows).to_csv(DEST / f"{cohort}_metrics.csv", index=False)
    contrast = []

    def delta(key, label, a):
        v, low, high = interval(a)
        contrast.append(
            dict(
                model=key,
                contrast=label,
                delta_auc=v,
                low=low,
                high=high,
                valid=int(np.isfinite(a[1:]).sum()),
            )
        )

    for b in ("sfcn", "dense"):
        for arch in ARCHS:
            key = b + "_" + arch
            five = draws[key + "_five"]
            delta(key, "five_minus_mri", five - draws[b + "_mri"])
            if cohort == "ADNI":
                for c in ("no_MMSE", "no_Digit", "five"):
                    delta(key, c + "_minus_seven", draws[key + "_" + c] - draws[key + "_seven"])
            elif cohort.startswith("NACC"):
                with np.load(DEST / "ADNI_draws.npz") as ref:
                    delta(key, "NACC5_minus_ADNI5", five - ref[key + "_five"])
                    delta(key, "NACC5_minus_ADNI7", five - ref[key + "_seven"])
                    delta(
                        key,
                        "change_in_fusion_gain",
                        five - draws[b + "_mri"] - (ref[key + "_five"] - ref[b + "_mri"]),
                    )
        if cohort.startswith("NACC"):
            with np.load(DEST / "ADNI_draws.npz") as ref:
                delta(b, "MRI_NACC_minus_ADNI", draws[b + "_mri"] - ref[b + "_mri"])
    pd.DataFrame(contrast).to_csv(DEST / f"{cohort}_contrasts.csv", index=False)


def encode(model, backbone, blocks):
    return torch.cat(
        [model.encoder.projection(describe(model, backbone, block.cuda())) for block in blocks]
    )


def trunk(model, backbone):
    layers = model.encoder.backbone
    return layers.feature_extractor[:4] if backbone == "sfcn" else layers[:-2]


@torch.inference_mode()
def run(cohort):
    os.umask(0o077)
    assert Path("/mnt/adni").is_mount()
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    raw = pd.read_csv(ROOT / "manifest.csv")
    dev = raw[raw.fold.ge(0)]
    assert set(dev.cohort) == {"ADNI"}
    if cohort in ["ADNI", "ADNI5", "OASIS3"]:
        source = "ADNI" if cohort.startswith("ADNI") else cohort
        cache = load(OUT / "features" / source / (TASK + ".pt"))
        d = (
            raw[raw.fold.lt(0) & raw.cohort.eq(source)]
            .set_index("session")
            .loc[cache["session"]]
            .reset_index()
        )
        np.testing.assert_allclose(
            cache["x"].numpy(), d[FEATURES].values, atol=1e-4, equal_nan=True
        )
        keep = (
            d[FEATURES if cohort == "ADNI" else [f for f in FEATURES if f not in MISSING["five"]]]
            .notna()
            .all(axis=1)
            .values
        )
        d = d.loc[keep].copy()
        assert len(d) == {"ADNI": 157, "ADNI5": 195, "OASIS3": 793}[cohort] and set(
            d.subject_id
        ).isdisjoint(dev.subject_id)
    else:
        folder = ROOT_N if cohort == "NACC" else ROOT_N / "pilot"
        d = pd.read_csv(folder / "multimodal_cohort.csv")
        assert d[["AGE", "PTEDUCAT", "APOE4", "Female", "TRABSCOR"]].notna().all().all()
        assert d.session.is_unique and d.days_visit_minus_scan.abs().max() <= 365
    print(cohort, len(d), d.subject_id.nunique(), flush=True)
    pred = {}
    hashes = {}
    for b in ("sfcn", "dense"):
        branch = (
            load_vision(b + "_tuned", CLASSES, "development", training_sessions=dev.session)
            .cuda()
            .eval()
        )
        if cohort in ("ADNI", "ADNI5", "OASIS3"):
            maps = cache[b][keep]
        else:
            maps = torch.cat(
                [
                    trunk_of(branch, b, x.cuda()).cpu()
                    for x in torch.utils.data.DataLoader(Scans(d), batch_size=1)
                ]
            )
        blocks = list(maps.split(8 if cohort == "ADNI" else 1))

        pred[b + "_mri"] = branch.head(encode(branch, b, blocks)).softmax(1).cpu().numpy()
        for arch in ARCHS:
            key = b + "_" + arch
            path = OUT / "models" / b / TASK / (arch + ".pt")
            obj = load(path)
            assert obj["sessions"] == sorted(dev.session) and obj["features"] == FEATURES
            assert obj["arch"] == arch and tuple(obj["classes"]) == CLASSES
            hashes[key] = sha(path)
            net = restore(path).cuda().eval()
            assert not any(p.requires_grad for p in net.parameters())

            refstate = trunk(branch, b).state_dict()
            assert all(
                torch.equal(v, refstate[k]) for k, v in trunk(net.vision, b).state_dict().items()
            )
            v = encode(net.vision, b, blocks)
            for cond in MISSING if cohort == "ADNI" else ["five"]:
                c = net.clinical.encoder(inputs(d, cond))
                p = net.fused(v, c).softmax(1).cpu().numpy()
                pred[key + "_" + cond] = p
                if cond == "seven":
                    with np.load(OUT / "predictions" / f"ADNI-{TASK}-{b}-{arch}.npz") as ref:
                        assert np.array_equal(ref["session"][keep], d.session)
                        np.testing.assert_allclose(p, ref["p"][keep], atol=0.003, rtol=0)
            del net
            print(key, flush=True)
        del branch, blocks, maps
        torch.cuda.empty_cache()
    d[["session", "subject_id", "Group"]].to_csv(DEST / f"{cohort}_index.csv", index=False)
    pd.Series(hashes).to_csv(DEST / f"{cohort}_hashes.csv")
    np.savez_compressed(DEST / f"{cohort}_predictions.npz", **pred)
    if cohort != "pilot":
        summarize(d, pred, cohort)
    if cohort == "NACC":
        # Same frozen models and raw predictions, limited to the ADNI window.
        inside = d.days_visit_minus_scan.abs().le(180).values
        summarize(d.loc[inside], {k: v[inside] for k, v in pred.items()}, "NACC180")
    print("Complete", cohort, flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ["ADNI", "NACC", "pilot", "OASIS3", "ADNI5"]
    run(sys.argv[1])
