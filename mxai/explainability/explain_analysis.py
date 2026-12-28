"""Participant-level inference. No model selection or pooling across tests."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import binomtest, false_discovery_control, rankdata

from mxai.explainability.explain_summary import FEATURES, NAMES, OUT, corr, partial

ROOT = OUT / "validation"
PUB = ROOT / "aggregates"
KEY = ["backbone", "task", "cohort"]
ID = KEY + ["subject"]
S = pd.read_csv(OUT / "regions.csv").voxels.to_numpy()
rng = np.random.default_rng(27042)
NBOOT = 2000


def identify(file: Path, z: dict[str, np.ndarray]) -> dict[str, str]:
    """Read the task and visit identifiers shared by the pilot and full-cohort archives."""
    b, t = file.parts[-3:-1]
    return {
        "backbone": b,
        "task": t,
        "cohort": z["cohort"].item(),
        "subject": str(z["subject_id" if "subject_id" in z else "subject"].item()),
        "session": z["session"].item(),
        "group": z["group"].item(),
    }


def summary(x: ArrayLike) -> list[float]:
    """Return finite count, median, bootstrap bounds and two-sided sign-test p-value."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [len(x), np.nan, np.nan, np.nan, np.nan]
    boot = np.median(rng.choice(x, (NBOOT, len(x))), 1)
    n = np.count_nonzero(x)
    p = binomtest(int((x > 0).sum()), n).pvalue if n else 1.0
    return [len(x), np.median(x), *np.quantile(boot, [0.025, 0.975]), p]


def table(
    df: pd.DataFrame,
    metrics: list[str],
    name: str,
    tests: Sequence[str] = (),
    keys: list[str] = KEY,
) -> pd.DataFrame:
    """Average visits within participants and adjust the requested tests as one family."""
    # Resampling visits directly would give repeat visitors more influence.
    participant = df.groupby(keys + ["subject"])[metrics].mean()
    rows = []
    for key, g in participant.groupby(level=keys):
        for m in metrics:
            if not g[m].notna().any():
                continue
            rows.append([*key, m, *summary(g[m])])
    a = pd.DataFrame(rows, columns=keys + ["metric", "n", "estimate", "low", "high", "p"])
    a.loc[~a.metric.isin(tests), "p"] = np.nan
    ok = a.p.notna()
    if ok.any():
        a.loc[ok, "q"] = false_discovery_control(a.loc[ok, "p"].values)
    a.to_csv(PUB / (name + ".csv"), index=False)
    return a


def precision() -> None:
    """Compare integration resolutions, parameter resets and modality masking in the pilot."""
    rows = []
    repeats = {}
    mask = None
    droprows = []
    for file in sorted((ROOT / "precision").glob("*/*/*.npz")):
        z = dict(np.load(OUT / "spatial" / file.relative_to(ROOT / "precision")))
        a = dict(np.load(file))
        assert a["session"] == z["session"]
        mask = z["brain_mask"]
        row = identify(file, z)
        for n, s in [(16, z), (64, a)]:
            err = abs(float(s["ig_sum"] - z["net_change"]))
            row["error" + str(n)] = err
            row["pass" + str(n)] = int(err <= 0.05 + 0.1 * abs(z["net_change"]))
            for j in ["blur", "replace"]:
                row[j + str(n)] = partial(s["roi_ig"][1], abs(z[j]), [S, z[j + "_change"]])
        row["improvement"] = row["error16"] - row["error64"]
        row["agreement"] = float(a["ig_agreement"])
        for i in range(4):
            row[f"stage{i}"] = float(a[f"random_{i}"])
        row["random_loss"] = row["stage0"] - row["stage3"]
        for k in ["C1", "C7"]:
            row[k] = corr(z[k + "_both"][mask], z[k + "_vision"][mask])
            p, q = [z[f"roi_{k}_{m}"][1] for m in ["both", "vision"]]
            if min(p.sum(), q.sum()) > 0:
                delta = q / q.sum() - p / p.sum()
                row[k + "_TV"] = abs(delta).sum() / 2
                for name, val in zip(NAMES, delta):
                    droprows.append(
                        {**identify(file, z), "region": name, "schedule": k, "shift": val}
                    )
        row["retention"] = row["C7"] - row["C1"]
        row["TV_change"] = row.get("C7_TV", np.nan) - row.get("C1_TV", np.nan)
        if "alt_ig" in a:
            row["repeat64"] = corr(a["ig"][mask], a["alt_ig"][mask])
            alt = float(z["alt_score"] - z["reference_score"])
            row["alt_error64"] = abs(float(a["alt_ig_sum"]) - alt)
            row["alt_pass64"] = int(row["alt_error64"] <= 0.05 + 0.1 * abs(alt))
            key = tuple(row[k] for k in KEY + ["group"])
            repeats.setdefault(key, []).append((row, a["ig"][mask], a["alt_ig"][mask]))
        rows.append(row)
    for grp in repeats.values():
        assert len(grp) == 8
        for r, u, _ in grp:
            r["other64"] = np.median(
                [corr(u, v) for q, _, v in grp if q["subject"] != r["subject"]]
            )
            r["gain64"] = r["repeat64"] - r["other64"]
    df = pd.DataFrame(rows)
    assert len(df) == 192 and not df.duplicated(ID).any()
    df.to_csv(ROOT / "private_precision.csv", index=False)
    df.groupby(KEY)[["pass16", "pass64", "alt_pass64"]].agg(["sum", "count"]).to_csv(
        PUB / "completeness.csv"
    )
    table(
        df,
        [k for k in df if k not in ID + ["group", "session"] and "pass" not in k],
        "pilot",
        ["gain64", "improvement", "random_loss", "retention", "TV_change"],
    )
    table(
        pd.DataFrame(droprows), ["shift"], "mask_regions", ["shift"], KEY + ["schedule", "region"]
    )
    print("Pilot", len(df), df[["pass16", "pass64", "alt_pass64"]].sum().to_dict(), flush=True)


def full() -> None:
    """Estimate regional effects for all visits and repeat after excluding pilot participants."""
    rows = []
    reg = []
    mixed = []
    pilot = set(pd.read_csv(OUT / "spatial_sample.csv").subject_id.astype(str))
    for idx, file in enumerate(sorted((ROOT / "full").glob("*/*/*.npz"))):
        z = dict(np.load(file))
        info = identify(file, z)
        r = info.copy()
        r["pilot"] = r["subject"] in pilot
        e = z["effects"].astype(float)
        energy = z["energy"]
        assert e.shape == (36, 9) and np.isfinite(e).all()
        r["drift"] = float(z["drift"])
        r["batch"] = float(z["batch_drift"])
        for key, i in [("blur", 0), ("replace", 14)]:
            eff = abs(e[i : i + 14, 0])
            for m in ["cam", "input", "anatomy"]:
                r[key + "_" + m] = partial(z[m], eff, [S, energy[i : i + 14]])
            r[key + "_advantage"] = r[key + "_cam"] - r[key + "_anatomy"]
            r[key + "_input_advantage"] = r[key + "_input"] - r[key + "_anatomy"]
        r["hippo"] = abs(e[0, 0]) - np.median(abs(e[28:, 0]))
        r["mismatch"] = np.median(abs(energy[28:] / energy[0] - 1))
        r["hippo_wins"] = float(r["hippo"] > 0)
        density = z["cam"] / S
        for k, name in enumerate(NAMES):
            reg.append(
                {
                    **info,
                    "region": name,
                    "cam": density[k] / density.mean() if density.mean() > 0 else np.nan,
                    "input": (z["input"] / S)[k] / (z["input"] / S).mean(),
                    "blur": abs(e[k, 0]),
                    "replace": abs(e[k + 14, 0]),
                }
            )
        # Feature-specific difference in differences, averaged across all 14 regions.
        for j, f in enumerate([*FEATURES, "all"]):
            if j < 7 and not z["observed"][j]:
                continue
            change = e[:, 0] - e[:, j + 1]
            mixed.append(
                {
                    **info,
                    "feature": f,
                    "hippo": change[0],
                    "absolute": abs(change[:14]).mean(),
                    "replacement": abs(change[14:28]).mean(),
                    "specificity": abs(change[0]) - np.median(abs(change[28:])),
                    **dict(zip(NAMES, abs(change[:14]))),
                }
            )
        rows.append(r)
        if idx % 500 == 0:
            print("Processed", idx, flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == 4056 and not df.duplicated(KEY + ["session"]).any()
    for (b, t), g in df.groupby(KEY[:2]):
        target = pd.read_csv(OUT / "coalitions" / f"{b}_{t}.csv")
        target = target[
            target.baseline & (target.method == "intermediate") & (target.contrast == "Dementia-CN")
        ]
        assert set(g.session) == set(target.session)
    df.to_csv(ROOT / "private_full.csv", index=False)
    counts = df.groupby(KEY).agg(
        visits=("session", "size"),
        people=("subject", "nunique"),
        max_drift=("drift", "max"),
        max_batch=("batch", "max"),
    )
    counts.to_csv(PUB / "coverage.csv")
    tests = [
        "hippo",
        "blur_cam",
        "blur_input",
        "blur_advantage",
        "blur_input_advantage",
        "replace_cam",
        "replace_input",
    ]
    table(df, [k for k in df if k not in ID + ["session", "group", "pilot"]], "full", tests)
    table(df[~df.pilot], tests, "independent", tests)
    paired = df.pivot(
        index=["task", "cohort", "subject", "session"], columns="backbone", values=tests
    )
    delta = paired.xs("dense", axis=1, level=1) - paired.xs("sfcn", axis=1, level=1)
    table(delta.reset_index(), tests, "paired", tests, ["task", "cohort"])
    mix = pd.DataFrame(mixed)
    table(
        mix,
        ["hippo", "absolute", "replacement", "specificity"],
        "interactions",
        ["hippo", "specificity"],
        KEY + ["feature"],
    )
    mix.groupby(KEY + ["feature", "subject"])[NAMES].mean().groupby(
        level=KEY + ["feature"]
    ).median().to_csv(PUB / "interaction_matrix.csv")
    regions = pd.DataFrame(reg)
    table(regions, ["cam", "input", "blur", "replace"], "regions", [], KEY + ["region"])
    cross(regions)


def cross(reg: pd.DataFrame) -> None:
    """Compare regional profiles across cohorts within each task and MRI backbone."""
    # Equal diagnostic weights. A participant with two diagnoses is drawn once per bootstrap.
    out = []
    profiles = []
    for (b, t), g in reg.groupby(KEY[:2]):
        for m in ["cam", "input", "blur", "replace"]:
            mats = {}
            for co, x in g.groupby("cohort"):
                a = (
                    x.pivot_table(index=["subject", "group"], columns="region", values=m)
                    .reindex(columns=NAMES)
                    .dropna()
                )
                ids = a.index.get_level_values(0).unique()
                weights = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=NBOOT)
                weights = np.vstack([np.ones(len(ids)), weights])
                groups = []
                for label, sub in a.groupby(level=1):
                    w = weights[:, ids.get_indexer(sub.index.get_level_values(0))]
                    groups.append((w @ sub.values) / np.maximum(w.sum(1, keepdims=True), 1))
                mean = np.mean(groups, axis=0)
                profiles.append([b, t, co, m, *mean[0]])
                vals = rankdata(mean, axis=1)
                vals -= vals.mean(1, keepdims=True)
                mats[co] = vals / np.linalg.norm(vals, axis=1, keepdims=True)
            for l, r in combinations(mats, 2):
                rho = (mats[l] * mats[r]).sum(1)
                out.append([b, t, m, l, r, rho[0], *np.quantile(rho[1:], [0.025, 0.975])])
    pd.DataFrame(
        out, columns=["backbone", "task", "metric", "first", "second", "rho", "low", "high"]
    ).to_csv(PUB / "cross.csv", index=False)
    pd.DataFrame(profiles, columns=KEY + ["metric"] + NAMES).to_csv(
        PUB / "profiles.csv", index=False
    )


if __name__ == "__main__":
    import sys

    PUB.mkdir(parents=True, exist_ok=True)
    if "full" not in sys.argv:
        precision()
    rng = np.random.default_rng(2027)
    if "pilot" not in sys.argv:
        full()
