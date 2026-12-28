"""Aggregate-only results for attribution, perturbation, repeatability and sanity tests."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import rankdata

from mxai.explainability.explain_setup import NAMES, OUT, frame
from mxai.models.clinical_encoder import FEATURES

KEY = ["backbone", "task", "cohort"]


def corr(x: ArrayLike, y: ArrayLike) -> float:
    """Compute Spearman correlation, returning NaN for a constant rank vector."""
    a = rankdata(x)
    b = rankdata(y)
    a -= a.mean()
    b -= b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return np.dot(a, b) / den if den else np.nan


def partial(x: ArrayLike, y: ArrayLike, z: Sequence[ArrayLike]) -> float:
    """Correlate rank residuals after adjusting both variables for the ranked covariates."""
    a = rankdata(x)
    b = rankdata(y)
    m = np.column_stack([np.ones(len(x)), *[rankdata(v) for v in z]])
    u, v = (
        a - m @ np.linalg.lstsq(m, a, rcond=None)[0],
        b - m @ np.linalg.lstsq(m, b, rcond=None)[0],
    )
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-10:
        return np.nan
    return np.corrcoef(u, v)[0, 1]


def clinical() -> None:
    """Summarize modality and clinical contributions by cohort and diagnosis."""
    files = list((OUT / "coalitions").glob("*.csv"))
    assert len(files) == 8
    d = pd.concat(pd.read_csv(f) for f in files)
    assert len(d) == 64668
    assert d[d.method == "stack"].interaction.abs().max() < 1e-10
    d = d[d.baseline].copy()
    x = frame().loc[d.session, FEATURES]
    assert np.array_equal(x.index, d.session)
    for k in FEATURES:
        d[k] = d[k].abs().mask(x[k].isna().values)
    for k in ["interaction", "mri_group", "clinical_group", "image_effect", "clinical_effect"]:
        d[k] = d[k].abs()
    cols = [
        "interaction",
        "mri_group",
        "clinical_group",
        "image_effect",
        "clinical_effect",
        *FEATURES,
    ]
    keys = KEY + ["contrast", "method"]
    g = d.groupby(keys + ["subject_id"])[cols].mean()
    av = g.groupby(level=keys).mean()
    av["participants"] = g.groupby(level=keys).size()
    av["visits"] = d.groupby(keys).size()
    av["MRI_share"] = av.mri_group / (av.mri_group + av.clinical_group)
    av.to_csv(OUT / "attribution_summary.csv")
    g.groupby(level=keys).count().to_csv(OUT / "observed_counts.csv")
    # Participant means first, then aggregate separately for each diagnostic label.
    by = (
        d.groupby(keys + ["group", "subject_id"])[cols]
        .mean()
        .groupby(level=keys + ["group"])
        .mean()
    )
    by.to_csv(OUT / "attribution_by_diagnosis.csv")
    print("Exact attribution summaries verified", flush=True)


def read_case(
    p: Path, sizes: np.ndarray
) -> tuple[dict[str, object], pd.DataFrame, dict[str, np.ndarray]]:
    """Extract visit metrics, regional measurements and the original arrays from a pilot archive."""
    z = dict(np.load(p))
    b, t = p.parts[-3:-1]
    num = int(p.stem)
    mask = z["brain_mask"]
    core = {
        k: z[k].item()
        for k in ["cohort", "group", "subject_id", "session", "score", "net_change", "ig_sum"]
    }
    core.update(backbone=b, task=t)
    core["ig_error"] = abs(core["net_change"] - core["ig_sum"])
    core["ig_pass"] = float(core["ig_error"] <= 0.05 + 0.10 * abs(core["net_change"]))
    for k in ["input", "ig", "vision"]:
        core[k + "_outside"] = z["outside_" + k].item()
    for name, l, r in [
        ("randomized_input", "input", "randomized"),
        ("clinical_context", "input", "median"),
        ("vision_map", "input", "vision"),
        ("method", "ig", "input"),
        ("anatomy", "ig", "anatomy"),
        ("C1_mask", "C1_both", "C1_vision"),
        ("C7_mask", "C7_both", "C7_vision"),
        ("C1_C7", "C1_both", "C7_both"),
    ]:
        core[name] = corr(z[l][mask], z[r][mask])
    regions = pd.DataFrame({"region": NAMES, "size": sizes})
    for k in ["input", "ig", "anatomy"]:
        regions[k] = z["roi_" + k][1] / sizes
        regions[k + "_signed"] = z["roi_" + k][0]
    for perturb in ["replace", "blur"]:
        eff = abs(z[perturb])
        energy = z[perturb + "_change"]
        regions[perturb] = eff
        regions[perturb + "_energy"] = energy
        core[perturb + "_energy_rho"] = corr(energy, eff)
        core[perturb + "_linear_rho"] = corr(abs(z[perturb + "_linear"]), eff)
        for method in ["ig", "input", "anatomy"]:
            raw = z["roi_" + method][1]
            core[method + "_" + perturb + "_rho"] = corr(raw, eff)
            core[method + "_" + perturb + "_adjusted"] = partial(raw, eff, [sizes, energy])
            core[method + "_" + perturb + "_signed"] = corr(z["roi_" + method][0], z[perturb])
    for k in ["cohort", "task", "backbone", "group", "subject_id", "session"]:
        regions[k] = core[k]
    for k in ["input", "ig"]:
        core[k + "_hippo_enrichment"] = regions[k].iloc[0] / np.average(regions[k], weights=sizes)
    if t == "CN_Dementia":
        core["repeat_type"] = str(z["repeat_type"])
        core["repeat_score_change"] = float(abs(z["score"] - z["alt_score"]))
        core["repeat_ig"] = corr(z["ig"][mask], z["alt_ig"][mask])
        core["repeat_input"] = corr(z["input"][mask], z["alt_input"][mask])
        core["repeat_roi"] = corr(z["roi_ig"][1] / sizes, z["roi_alt_ig"][1] / sizes)
        core["alt_ig_error"] = abs(float(z["alt_score"] - z["reference_score"] - z["alt_ig_sum"]))
        ctrl = dict(np.load(OUT / "controls" / f"{b}_{num:03}.npz"))
        assert ctrl["session"] == z["session"]
        np.testing.assert_allclose(ctrl["change"][0], z["blur"][0], atol=0.002)
        changes = abs(ctrl["change"])
        core["hippo_blur"] = changes[0]
        core["matched_blur"] = np.median(changes[1:])
        core["hippo_diff"] = changes[0] - core["matched_blur"]
        core["hippo_win"] = float(core["hippo_diff"] > 0)
        core["energy_mismatch"] = np.median(abs(ctrl["energy"][1:] / ctrl["energy"][0] - 1))
        core["exterior_effect"] = abs(float(ctrl["exterior"]))
        if "ig64" in ctrl:
            core["ig64_error"] = abs(float(ctrl["ig64_sum"] - z["net_change"]))
            core["ig_resolution"] = corr(z["ig"][mask], ctrl["ig64"][mask])
            core["randomized_ig"] = corr(z["ig"][mask], ctrl["random_ig"][mask])
    return core, regions, z


def spatial() -> None:
    """Aggregate regional sensitivity and repeatability measurements across pilot visits."""
    sizes = pd.read_csv(OUT / "regions.csv").voxels.to_numpy()
    files = sorted((OUT / "spatial").glob("*/*/*.npz"))
    assert len(files) == 192 and len(list((OUT / "controls").glob("*.npz"))) == 96
    rows = []
    reg = []
    matched = {}
    for p in files:
        r, tab, z = read_case(p, sizes)
        rows.append(r)
        reg.append(tab)
        if r["task"] == "CN_Dementia":
            matched.setdefault((r["backbone"], r["cohort"], r["group"]), []).append((r, z))
    for key, block in matched.items():
        assert len(block) == 8 and len({r["subject_id"] for r, z in block}) == 8
        mask = block[0][1]["brain_mask"]
        for method in ["ig", "input"]:
            ref = rankdata(np.stack([z[method][mask] for r, z in block]), axis=1)
            alt = rankdata(np.stack([z["alt_" + method][mask] for r, z in block]), axis=1)
            mat = np.corrcoef(np.vstack([ref, alt]))[:8, 8:]
            for i, (r, z) in enumerate(block):
                assert np.isclose(mat[i, i], r["repeat_" + method], equal_nan=True)
                r["other_" + method] = np.median(np.delete(mat[i], i))
                r["gain_" + method] = r["repeat_" + method] - r["other_" + method]
    cases = pd.DataFrame(rows)
    cases.to_csv(OUT / "private_spatial_measures.csv", index=False)
    allreg = pd.concat(reg)
    allreg.to_csv(OUT / "private_regional_measures.csv", index=False)
    allreg.groupby(KEY + ["region"])[
        ["size", "input", "ig", "replace", "blur", "anatomy"]
    ].median().to_csv(OUT / "regional_summary.csv")
    # Stratified participant bootstrap. Each cell contains one index scan per person.
    results = []
    for key, cell in cases.groupby(KEY):
        assert cell.subject_id.is_unique
        for col in cell.select_dtypes("number"):
            data = cell.dropna(subset=[col])
            if data.empty:
                continue
            rng = np.random.default_rng(42)
            draws = np.hstack(
                [rng.choice(g[col].to_numpy(), (2000, len(g))) for _, g in data.groupby("group")]
            )
            fn = np.mean if col in ("hippo_win", "ig_pass") else np.median
            low, high = np.percentile(fn(draws, axis=1), [2.5, 97.5])
            results.append(
                dict(
                    zip(KEY, key),
                    metric=col,
                    n=len(data),
                    estimate=fn(data[col]),
                    low=low,
                    high=high,
                )
            )
    pd.DataFrame(results).to_csv(OUT / "spatial_summary.csv", index=False)
    print("Scored", len(cases), "model-scan cases", flush=True)


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    clinical()
    if "--clinical" not in sys.argv:
        spatial()
