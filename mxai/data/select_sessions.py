"""Label-blind, automated MRI screening and deterministic per-session selection."""

import nibabel as nib
import pandas as pd
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw
from mxai.data.align_clinical import OUT, DATA_DIR, PRIMARY, windows


def template():
    m = nib.load(DATA_DIR / "mni152.nii.gz").get_fdata()
    grid = np.mgrid[2:128:4, 2:128:4, 2:128:4] * np.array(m.shape)[:, None, None, None] / 128
    ref = map_coordinates(m, grid, order=1).ravel()
    return (ref - ref.mean()) / ref.std()


def correlations(q, thumbs):
    ref = template()
    # Full-resolution voxel hashes are authoritative. Compare downsampled
    # normalized arrays to flag near-identical images for review.
    small = np.empty((len(q), 16**3), dtype=np.float32)
    scores = []
    for i in range(0, len(q), 128):
        chunk = np.nan_to_num(thumbs[i : i + 128])
        x = chunk.reshape(len(chunk), -1)
        x -= x.mean(axis=1, keepdims=True)
        x /= x.std(axis=1, keepdims=True).clip(min=1e-8)
        scores.extend(x @ ref / ref.size)
        small[i : i + len(chunk)] = chunk[:, ::2, ::2, ::2].reshape(len(chunk), -1)
    q["template_r"] = scores
    small -= small.mean(axis=1, keepdims=True)
    small /= np.linalg.norm(small, axis=1, keepdims=True).clip(min=1e-8)
    pairs = []
    for i in range(0, len(q), 256):
        block = small[i : i + 256] @ small.T
        for a, b in zip(*np.where(block >= 0.999)):
            j = i + a
            if j >= b:
                continue
            pairs.append(
                (
                    j,
                    b,
                    block[a, b],
                    q.at[j, "subject_id"] == q.at[b, "subject_id"],
                    q.at[j, "session"] == q.at[b, "session"],
                    q.at[j, "voxel_hash"] == q.at[b, "voxel_hash"],
                )
            )
    pairs = pd.DataFrame(
        pairs, columns=["left", "right", "r", "same_subject", "same_session", "exact"]
    )
    pairs.to_csv(OUT / "near_duplicates.csv", index=False)
    bad = pairs[~pairs.same_subject.astype(bool)]
    q["near_cross_subject"] = q.index.isin(bad.left) | q.index.isin(bad.right)


def montage(rows, thumbs, path):
    if not len(rows):
        return
    im = Image.new("RGB", (4 * 240, ((len(rows) + 3) // 4) * 106), "#101520")
    draw = ImageDraw.Draw(im)
    for j, (i, row) in enumerate(rows.iterrows()):
        v = thumbs[i]
        slices = [v[16, :, :], v[:, 16, :], v[:, :, 16]]
        pixels = np.hstack([np.rot90(a) for a in slices])
        tile = Image.fromarray(np.clip((pixels + 1) * 75, 0, 255).astype("uint8"))
        x, y = j % 4 * 240, j // 4 * 106
        im.paste(tile.resize((237, 79)), (x, y))
        draw.text(
            (x + 3, y + 80),
            f"{i}  {row.cohort}  r={row.template_r:.2f}  fg={row.coverage:.2f}",
            fill="white",
        )
    im.save(path)


def main():
    q = pd.read_csv(OUT / "image_checks.csv")
    x = pd.read_csv(OUT / "aligned.csv")
    assert set(q.processed_path) == set(x.processed_path)
    q = q.merge(x, on="processed_path", validate="1:1", sort=False)
    q.index.name = "qc_id"
    thumbs = np.load(OUT / "previews.npy", mmap_mode="r")
    assert len(thumbs) == len(q)
    correlations(q, thumbs)
    q["max_face"] = [
        max((abs(np.take(v, j, axis=i) - bg) > 0.1 * sd).mean() for i in range(3) for j in (0, -1))
        for v, bg, sd in zip(thumbs, q.background, q.sd)
    ]
    q["cross_subject"] = q.groupby("voxel_hash").subject_id.transform("nunique").gt(1)
    q["repeated_voxels"] = q.voxel_hash.notna() & q.voxel_hash.duplicated(keep=False)
    q["repeated_bytes"] = q.file_hash.notna() & q.file_hash.duplicated(keep=False)
    q["geometry_ok"] = q.affine.eq(q.loc[q.split.eq("train"), "affine"].mode().iloc[0])
    q["qc"] = np.select(
        [
            q.error.notna(),
            ~q.geometry_ok,
            q.cross_subject,
            q.near_cross_subject,
            ~q.coverage.between(0.15, 0.75),
            q.edge.gt(0.15) | q.max_face.gt(0.30),
            q.center_offset.gt(16),
            q.template_r.lt(0.5),
            ~q.sd.between(0.75, 1.25) | q["mean"].abs().gt(0.25),
        ],
        [
            "invalid_file",
            "geometry",
            "shared_image",
            "near_cross_subject",
            "coverage",
            "border",
            "off_center",
            "low_registration",
            "intensity",
        ],
        default="pass",
    )
    q["decision"] = q.qc
    eligible = q[q.qc.eq("pass")].sort_values(
        ["template_r", "edge", "processed_path"], ascending=[False, True, True]
    )
    eligible = eligible.assign(late=eligible.gap_days.gt(PRIMARY)).sort_values(
        "late", kind="stable"
    )
    unique = eligible.drop_duplicates("voxel_hash")
    q.loc[eligible.index, "decision"] = "duplicate"
    q.loc[unique.index, "decision"] = "session_alternative"
    # Prefer in-window scans if shared voxel arrays exist on different dates.
    chosen = unique.drop_duplicates(["cohort", "session"])
    q.loc[chosen.index, "decision"] = "outside_primary_window"
    q.loc[chosen[chosen.gap_days.le(PRIMARY)].index, "decision"] = "selected"
    q["representative"] = q.index.isin(chosen.index)
    q.groupby(["cohort", "Group", "decision"]).size().rename("files").to_csv(OUT / "attrition.csv")
    windows(x).to_csv(OUT / "windows_before_qc.csv", index=False)
    windows(chosen).to_csv(OUT / "windows.csv", index=False)
    q.to_csv(OUT / "audit.csv")
    for cohort, rows in q.groupby("cohort"):
        print(cohort, rows.decision.value_counts(), rows.template_r.describe(), sep="\n")
        print(rows.affine.value_counts().head())
        selected = rows[rows.decision.eq("selected")]
        montage(selected.nsmallest(16, "template_r"), thumbs, OUT / f"{cohort}_lowest.png")
        montage(
            selected.sample(min(16, len(selected)), random_state=42),
            thumbs,
            OUT / f"{cohort}_sample.png",
        )
        montage(
            rows[rows.qc.ne("pass")].nlargest(16, "template_r"),
            thumbs,
            OUT / f"{cohort}_excluded.png",
        )


if __name__ == "__main__":
    main()
