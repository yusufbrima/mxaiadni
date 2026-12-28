"""Control for ROI size, shape, perturbation magnitude and exterior signal."""

from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

from mxai.explainability.explain_spatial import (
    FEATURES,
    OUT,
    branches,
    down,
    frame,
    grid,
    ig,
    leader,
    margin,
    read,
    reset,
)

DEST = OUT / "controls"


def bank(atlas: np.ndarray, brain: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Construct the original hippocampal mask and shape-matched translations inside the brain."""
    # Translate a bilateral mask without wraparound or scaling.
    coords = np.argwhere(atlas == 1)
    offsets = [(0, 0, 0)]
    for d in itertools.product(range(-24, 49, 8), range(-40, 41, 8), [-8, 0, 8]):
        u = coords + np.array(d)
        if u.min() < 4 or u.max() > 123:
            continue
        key = tuple(u.T)
        if brain[key].mean() < 0.98 or np.mean(atlas[key] == 1) > 0.01:
            continue
        offsets.append(d)
    assert len(offsets) > 20
    return np.stack(
        [np.ravel_multi_index(tuple((coords + d).T), brain.shape) for d in offsets]
    ), offsets


def main() -> None:
    """Evaluate hippocampal sensitivity against translated masks of the same shape."""
    os.umask(0o077)
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    atlas = read(OUT / "atlas.nii.gz")
    brain = read(OUT / "template_mask.nii.gz") > 0
    coords, offsets = bank(atlas, brain)
    print("Candidate control masks", len(coords) - 1, flush=True)
    mask = grid(gaussian_filter((atlas == 1).astype("float32"), 1.0))
    ref = grid(read(OUT / "reference.nii.gz"))
    edge = grid(gaussian_filter((~brain).astype("float32"), 1.0))
    frame0 = frame()
    sample = pd.read_csv(OUT / "spatial_sample.csv")
    sample = sample[sample.Group != "MCI"].reset_index(drop=True)
    classes = ("CN", "Dementia")
    for b in ("dense", "sfcn"):
        net = branches(b, classes, leader(b, "CN_Dementia"))[0].eval().requires_grad_(False)
        rnd = reset(net, b)
        for j, r in sample.iterrows():
            path = DEST / f"{b}_{j:03}.npz"
            if path.exists():
                continue
            c = torch.tensor(
                frame0.loc[r.session, FEATURES].to_numpy(dtype="float32"), device="cuda"
            )[None, :]
            x = grid(read(r.processed_path))
            blur = grid(gaussian_filter(x.cpu().numpy()[0, 0], 2.0))
            energy = (blur - x).abs().flatten().cpu().numpy()[coords].mean(1)
            # Select only by input energy before running the model.
            picked = np.argsort(abs(energy[1:] - energy[0]))[:8] + 1
            masks = torch.cat([mask] + [mask.roll(offsets[k], dims=(2, 3, 4)) for k in picked])
            with torch.no_grad():
                z = (blur - x) * masks
                y = margin(net, x, c)
                change = torch.cat([y - margin(net, x + delta, c) for delta in z.split(4)])
                l1 = z.abs().flatten(1).sum(1)
                exterior = y - margin(net, x + edge * (ref - x), c)
                result = {
                    "session": r.session,
                    "subject_id": r.subject_id,
                    "group": r.Group,
                    "cohort": r.cohort,
                    "change": change.cpu().numpy(),
                    "energy": l1.cpu().numpy(),
                    "shift": np.array(offsets)[picked],
                    "exterior": exterior.item(),
                    "margin": y.item(),
                }
            # One predetermined subject in each group/cohort for numerical checks.
            if j % 8 == 0:
                full = ig(net, x, c, ref, steps=64)
                null = ig(rnd, x, c, ref)
                result.update(ig64=down(full), ig64_sum=full.sum().item(), random_ig=down(null))
            with path.with_suffix(".tmp").open("wb") as fp:
                np.savez_compressed(fp, **result)
            path.with_suffix(".tmp").replace(path)
            print(b, j + 1, "/ 48", flush=True)


if __name__ == "__main__":
    main()
