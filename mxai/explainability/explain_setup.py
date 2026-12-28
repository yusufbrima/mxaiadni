"""Construct a common anatomical index, never changing any model inputs."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

from mxai.config import DATA_DIR, RESULTS_DIR

REV = RESULTS_DIR / "revision"
OUT = REV / "explainability"
MIR = Path("/mnt/adni/MIRIAD/imaging_audit")
ATLAS = Path.home() / ".cache/xai-atlas"
TARGETS = ["Hippocampus", "Parahippocampal", "Amygdala", "Posterior cingulate", "Precuneus"]
NAMES = TARGETS + [
    "Lateral ventricle",
    "Thalamus",
    "Caudate",
    "Putamen",
    "Precentral",
    "Occipital pole",
    "Insula",
    "Frontal pole",
    "Angular",
]
DIGESTS = [
    "c1f8e2f186306404f6b6bf74adeb23394d76e3446a911e79454fe6a4a37ae89d",
    "e036bbcfe2e53f64d3bc5508faa5235ea6f013431a80f2787d7c2efdecc606b4",
]


def frame() -> pd.DataFrame:
    """Index held-out ADNI, OASIS-3 and MIRIAD visits by unique session after checking separation."""
    df = pd.read_csv(REV / "foundation" / "manifest.csv")
    mir = pd.read_csv(MIR / "multimodal_visits.csv")
    both = pd.concat([df[df.fold.lt(0)], mir], ignore_index=True)
    assert both.session.is_unique and set(both.subject_id).isdisjoint(df[df.fold.ge(0)].subject_id)
    return both.set_index("session")


def read(path: str | Path) -> np.ndarray:
    """Read a float32 MRI in depth, height, width order with contiguous storage."""
    return nib.load(path).get_fdata(dtype=np.float32).transpose(2, 1, 0).copy()


def main() -> None:
    """Verify atlas downloads and resample anatomical labels to the common MRI grid."""
    import matplotlib
    import requests

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    ATLAS.mkdir(exist_ok=True, parents=True)
    template = nib.load(DATA_DIR / "mni152.nii.gz")
    aff = template.affine @ np.diag([*(np.array(template.shape) / 128), 1])
    dest = ((128,) * 3, aff)
    target = resample_from_to(template, dest, order=1).get_fdata(dtype=np.float32)
    files = []
    for kind, digest in zip(["HOCPA", "HOSPA"], DIGESTS):
        name = f"tpl-MNI152NLin6Asym_atlas-{kind}_seg-th25_res-2_dseg.nii.gz"
        path = ATLAS / name
        if not path.exists():
            r = requests.get(
                "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/" + name, timeout=40
            )
            r.raise_for_status()
            path.write_bytes(r.content)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        files.append(resample_from_to(nib.load(path), dest, order=0).get_fdata().astype(int))
    co, su = files
    labels = np.zeros_like(co, dtype=np.int16)
    for i, (atlas, ids) in enumerate(
        [
            (su, [9, 19]),
            (co, [34, 35]),
            (su, [10, 20]),
            (co, [30]),
            (co, [31]),
            (su, [3, 14]),
            (su, [4, 15]),
            (su, [5, 16]),
            (su, [6, 17]),
            (co, [7]),
            (co, [48]),
            (co, [2]),
            (co, [1]),
            (co, [21]),
        ],
        1,
    ):
        labels[np.isin(atlas, ids) & (labels == 0)] = i
    for k in (9, 19):
        center = np.argwhere(su == k).mean(0)
        mm = nib.affines.apply_affine(aff, center)
        print("Hippocampus", k, mm)
        assert (mm[0] < 0) == (k == 9) and -42 < mm[1] < 0 and -30 < mm[2] < 1
    mask = ndi.binary_fill_holes(target > 1)
    print("template mask", mask.mean(), "atlas coverage", mask[labels > 0].mean())
    assert mask[labels > 0].mean() > 0.90
    df = pd.read_csv(REV / "foundation" / "manifest.csv")
    cn = (
        df[(df.split == "train") & (df.Group == "CN")]
        .sort_values("session")
        .drop_duplicates("subject_id")
    )
    ref = cn.sample(n=min(48, len(cn)), random_state=42)
    assert set(ref.cohort) == {"ADNI"}
    ref[["subject_id", "session"]].to_csv(OUT / "reference_sessions.csv", index=False)
    mean = np.zeros_like(target)
    for path in ref.processed_path:
        im = nib.load(path)
        assert np.allclose(im.affine[:3, :3], aff[:3, :3], atol=1e-5)
        mean += im.get_fdata(dtype=np.float32) / len(ref)
    for name, vol in [
        ("atlas", labels),
        ("reference", mean),
        ("template_mask", mask.astype("uint8")),
    ]:
        nib.save(nib.Nifti1Image(vol, aff), OUT / (name + ".nii.gz"))
    pd.DataFrame(
        {
            "label": range(1, len(NAMES) + 1),
            "name": NAMES,
            "voxels": np.bincount(labels.ravel())[1:],
        }
    ).to_csv(OUT / "regions.csv", index=False)
    ex = frame().groupby("cohort").first()
    panels = [("Template", target), ("ADNI train mean", mean)] + [
        (cohort, read(row.processed_path).T) for cohort, row in ex.iterrows()
    ]
    fig, axes = plt.subplots(len(panels), 4, figsize=(10, 11))
    for row, (name, vol) in enumerate(panels):
        print(name, round(np.corrcoef(vol.ravel(), target.ravel())[0, 1], 3))
        for j, (axis, idx) in enumerate([(1, 60), (1, 65), (2, 46), (2, 74)]):
            ax = axes[row, j]
            ax.imshow(np.take(vol, idx, axis=axis).T, cmap="gray", origin="lower")
            for i, color in [(1, "#20efbc"), (2, "#efbc20"), (4, "#30beff"), (6, "#ff4688")]:
                roi = np.take(labels == i, idx, axis=axis).T
                if roi.any():
                    ax.contour(roi, [0.5], colors=color, linewidths=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name)
    fig.suptitle(
        "Template-space QC   |   hippocampus (green), parahippocampal (gold), posterior cingulate (blue), ventricles (pink)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(OUT / "geometry.png", dpi=90)


if __name__ == "__main__":
    main()
