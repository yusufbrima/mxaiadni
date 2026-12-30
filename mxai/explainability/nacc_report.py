"""Paired missing-input and diagnosis-balanced, participant-resampled transfer analyses."""

import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control, rankdata

from mxai.explainability.explain_analysis import NAMES, S, corr, partial
from mxai.explainability.nacc_xai import (
    COND,
    DEST,
    EVAL,
    FEATURES,
    MODELS,
    TASK,
    label,
    leader,
    manifest,
    sha,
)

PILOT = "--test" in sys.argv
PUB = DEST / ("test" if PILOT else "aggregate")
RNG = np.random.default_rng(27042)
BOOT = 20 if PILOT else 1000
KEY = ["backbone", "cohort", "condition"]


def measure(z, cond):
    def get(key):
        return z[cond + "_" + key]

    e = get("effects").astype(float)
    phi = get("phi")
    m = np.abs(get("group_mri"))
    c = np.abs(get("group_clinical"))
    share = m / np.maximum(m + c, 1e-12)
    r = dict(
        mri_share=share[0],
        reference_shift=np.median(abs(share[1:] - share[0])),
        hippo_control=abs(e[0, 0]) - np.median(abs(e[28:, 0])),
        drift=get("drift").item(),
    )
    profiles = {}
    for method in ["cam", "input", "anatomy"]:
        density = get(method) / S
        profiles[method] = density / max(density.mean(), 1e-15)
    for kind, i in [("blur", 0), ("replace", 14)]:
        eff = abs(e[i : i + 14, 0])
        profiles[kind] = eff
        for method in ["cam", "input", "anatomy"]:
            r[kind + "_" + method] = partial(get(method), eff, [S, z["energy"][i : i + 14]])
        r[kind + "_advantage"] = r[kind + "_cam"] - r[kind + "_anatomy"]
    if cond == "five":
        r["reset_rank"] = corr(get("cam") / S, get("reset_cam") / S)
        r["reset_fidelity"] = partial(get("reset_cam"), abs(e[:14, 0]), [S, z["energy"][:14]])
        r["reset_loss"] = r["blur_cam"] - r["reset_fidelity"]
    for j, name in enumerate(["MRI"] + FEATURES):
        if j - 1 in COND[cond]:
            continue
        r["abs_phi_" + name] = abs(phi[0, j])
        if j:
            for kind, i in [("blur", 0), ("replace", 14)]:
                r[kind + "_interaction_" + name] = np.abs(
                    e[i : i + 14, 0] - e[i : i + 14, j]
                ).mean()
    return r, profiles


def collect():
    rows, regions, pairs = [], [], []
    for b in ["dense", "sfcn"]:
        digest = sha(MODELS / "models" / b / TASK / (leader(b, TASK) + ".pt"))
        for co in ["ADNI", "OASIS3", "NACC"]:
            folder = DEST / b / co
            if PILOT and not folder.exists():
                continue
            df = manifest(co)
            if co == "NACC":
                idx = pd.read_csv(EVAL / "transfer/NACC_index.csv")
                with np.load(EVAL / "transfer/NACC_predictions.npz") as p:
                    expected = dict(zip(idx.session, p[b + "_" + leader(b, TASK) + "_five"]))
            n = 0
            for row in df.itertuples():
                file = folder / (label(row.session) + ".npz")
                if PILOT and not file.exists():
                    continue
                with np.load(file) as f:
                    z = dict(f)
                assert z["sha"].item() == digest and z["session"].item() == row.session
                assert z["subject"].item() == row.subject_id and z["group"].item() == row.Group
                meta = dict(
                    backbone=b,
                    cohort=co,
                    subject=row.subject_id,
                    session=row.session,
                    group=row.Group,
                    days=getattr(row, "days_visit_minus_scan", 0),
                )
                if co == "NACC":
                    meta["prob_drift"] = abs(expected[row.session] - z["five_prob"]).max()
                vals = {}
                for cond in COND:
                    if cond + "_effects" not in z:
                        continue
                    r, pf = measure(z, cond)
                    vals[cond] = (r, pf)
                    rows.append(dict(**meta, condition=cond, **r))
                    for method, x in pf.items():
                        regions.append(
                            dict(**meta, condition=cond, method=method, **dict(zip(NAMES, x)))
                        )
                if "seven" in vals:
                    a, pa = vals["seven"]
                    for k, (r, pf) in vals.items():
                        if k == "seven":
                            continue
                        pairs.append(
                            dict(
                                **meta,
                                condition=k,
                                share_change=r["mri_share"] - a["mri_share"],
                                fidelity_change=r["blur_cam"] - a["blur_cam"],
                                cam_agreement=corr(pf["cam"], pa["cam"]),
                                response_agreement=corr(pf["blur"], pa["blur"]),
                            )
                        )
                n += 1
            print("summarized", b, co, n, flush=True)
            if not PILOT:
                assert n == len(df)
    return pd.DataFrame(rows), pd.DataFrame(regions), pd.DataFrame(pairs)


def table(d, metrics, file):
    rows = []
    for key, g in d.groupby(KEY):
        x = g.groupby("subject")[metrics].mean()
        for k in metrics:
            v = x[k].dropna().to_numpy()
            if not len(v):
                continue
            draws = np.concatenate(
                [
                    np.median(RNG.choice(v, (min(50, BOOT - i), len(v))), axis=1)
                    for i in range(0, BOOT, 50)
                ]
            )
            nz = (v != 0).sum()
            p = (
                binomtest(int((v > 0).sum()), nz).pvalue
                if nz
                and k
                in (
                    "blur_cam",
                    "replace_cam",
                    "blur_advantage",
                    "replace_advantage",
                    "reset_loss",
                    "hippo_control",
                    "share_change",
                    "fidelity_change",
                    "repeat_gain",
                )
                else np.nan
            )
            rows.append(
                dict(
                    **dict(zip(KEY, key)),
                    metric=k,
                    participants=len(v),
                    point=np.median(v),
                    low=np.quantile(draws, 0.025),
                    high=np.quantile(draws, 0.975),
                    p=p,
                )
            )
    t = pd.DataFrame(rows)
    ix = t.p.notna()
    if ix.any():
        t.loc[ix, "q"] = false_discovery_control(t.loc[ix, "p"].values)
    t.to_csv(PUB / file, index=False)


def cross(reg):
    output = []
    profiles = []
    for (b, m), g in reg[reg.condition.eq("five")].groupby(["backbone", "method"]):
        ranks = {}
        for co, sub in g.groupby("cohort"):
            a = sub.groupby(["subject", "group"])[NAMES].mean().dropna()
            ids = a.index.get_level_values(0).unique()
            if len(a.index.get_level_values(1).unique()) != 3:
                continue
            samples = []
            for i in range(0, BOOT, 50):
                w = RNG.multinomial(len(ids), np.ones(len(ids)) / len(ids), min(50, BOOT - i))
                if i == 0:
                    w = np.vstack([np.ones(len(ids)), w])
                pieces = []
                for _, s in a.groupby(level=1):
                    weights = w[:, ids.get_indexer(s.index.get_level_values(0))]
                    with np.errstate(invalid="ignore"):
                        pieces.append((weights @ s.values) / weights.sum(axis=1, keepdims=True))
                samples.append(np.mean(pieces, axis=0))
            means = np.vstack(samples)
            profiles.append(dict(backbone=b, method=m, cohort=co, **dict(zip(NAMES, means[0]))))
            r = rankdata(means, axis=1)
            r -= r.mean(axis=1, keepdims=True)
            ranks[co] = r / np.linalg.norm(r, axis=1, keepdims=True)
        for a, c in itertools.combinations(sorted(ranks), 2):
            rho = (ranks[a] * ranks[c]).sum(1)
            output.append(
                dict(
                    backbone=b,
                    method=m,
                    first=a,
                    second=c,
                    rho=rho[0],
                    low=np.nanquantile(rho[1:], 0.025),
                    high=np.nanquantile(rho[1:], 0.975),
                    valid=np.isfinite(rho[1:]).sum(),
                )
            )
    pd.DataFrame(output).to_csv(PUB / "cross.csv", index=False)
    pd.DataFrame(profiles).to_csv(PUB / "profiles.csv", index=False)


def repeats(reg):
    visits = []
    for (b, co, group), g in reg[(reg.method == "cam") & (reg.condition == "five")].groupby(
        ["backbone", "cohort", "group"]
    ):
        g = g.sort_values("session")
        peers = g.drop_duplicates("subject").set_index("subject")
        if len(peers) < 2:
            continue
        for subject, x in g.groupby("subject"):
            if len(x) < 2:
                continue
            a = x[NAMES].to_numpy()
            same = np.median([corr(a[0], v) for v in a[1:]])
            pool = peers.index[peers.index != subject]
            choice = RNG.choice(pool, size=min(20, len(pool)), replace=False)
            other = np.median([corr(a[0], v) for v in peers.loc[choice, NAMES].values])
            visits.append(
                dict(
                    backbone=b,
                    cohort=co,
                    condition="five",
                    subject=subject,
                    within=same,
                    peer=other,
                    repeat_gain=same - other,
                )
            )
    if visits:
        table(pd.DataFrame(visits), ["within", "peer", "repeat_gain"], "repeats.csv")


def main():
    os.umask(0o077)
    PUB.mkdir(parents=True, exist_ok=True)
    d, reg, pairs = collect()
    for name, x in [("metrics", d), ("regions", reg), ("paired", pairs)]:
        x.to_csv(
            PUB.parent / ("private_" + name + ("_test" if PILOT else "") + ".csv.gz"), index=False
        )
    d.groupby(KEY).agg(
        scans=("session", "size"),
        participants=("subject", "nunique"),
        max_margin_drift=("drift", "max"),
    ).to_csv(PUB / "coverage.csv")
    if not PILOT:
        assert len(pairs) == 157 * 3 * 2
        assert d.loc[d.cohort.eq("NACC"), "prob_drift"].max() < 0.003
    metrics = [
        k
        for k in d
        if k not in KEY + ["subject", "session", "group", "days", "prob_drift", "drift"]
    ]
    table(d, metrics, "metrics.csv")
    if len(pairs):
        table(
            pairs,
            ["share_change", "fidelity_change", "cam_agreement", "response_agreement"],
            "ablation.csv",
        )
    cross(reg)
    repeats(reg)
    if not PILOT and d.loc[d.cohort.eq("NACC"), "days"].abs().gt(180).any():
        table(d[d.cohort.eq("NACC") & d.days.abs().le(180)], metrics, "NACC180.csv")
        cross180 = reg[reg.cohort.ne("NACC") | reg.days.abs().le(180)]
        (PUB / "cross.csv").rename(PUB / "primary.csv")
        (PUB / "profiles.csv").rename(PUB / "primary_profiles.csv")
        cross(cross180)
        for name, primary in [("cross", "primary"), ("profiles", "primary_profiles")]:
            (PUB / (name + ".csv")).rename(PUB / (name + "180.csv"))
            (PUB / (primary + ".csv")).rename(PUB / (name + ".csv"))
    print("Aggregates ready", PUB, flush=True)


if __name__ == "__main__":
    main()
