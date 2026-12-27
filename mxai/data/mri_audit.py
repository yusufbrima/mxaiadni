"""One pass over registered NIfTIs. Cache inexpensive audit summaries and QC previews."""

import gzip
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from mxai.config import RESULTS_DIR

ROOT = RESULTS_DIR / "revision"
OUT = ROOT / "foundation"


def inspect(path):
    record = dict(processed_path=path, error="")
    thumb = np.zeros((32, 32, 32), dtype=np.float32)
    try:
        b = Path(path).read_bytes()
        record.update(bytes=len(b), file_hash=hashlib.sha256(b).hexdigest())
        img = nib.Nifti1Image.from_bytes(gzip.decompress(b) if path.endswith(".gz") else b)
        a = np.ascontiguousarray(img.dataobj, dtype="<f4")
        record.update(
            shape=str(a.shape),
            orientation="".join(nib.aff2axcodes(img.affine)),
            affine=str(img.affine.round(5).tolist()),
            voxel_hash=hashlib.sha256(a).hexdigest(),
        )
        for j, v in enumerate(img.header.get_zooms()[:3]):
            record[f"spacing_{j}"] = float(v)
        if (
            a.shape != (128, 128, 128)
            or not np.isfinite(a).all()
            or not np.isfinite(img.affine).all()
        ):
            raise ValueError("shape or nonfinite values")
        mean, sd = float(a.mean(dtype=float)), float(a.std(dtype=float))
        if sd < 1e-6:
            raise ValueError("constant")
        thumb = a[2::4, 2::4, 2::4].copy()
        bg = np.median(a[np.ix_([0, -1], [0, -1], [0, -1])])
        fg = abs(a - bg) > 0.1 * sd
        border = np.concatenate([np.take(fg, [0, -1], axis=i).ravel() for i in range(3)])
        center = [
            np.average(np.arange(128), weights=fg.sum(axis=tuple(set(range(3)) - {i})))
            for i in range(3)
        ]
        record.update(
            mean=mean,
            sd=sd,
            minimum=a.min(),
            maximum=a.max(),
            background=bg,
            coverage=fg.mean(),
            edge=border.mean(),
            center_offset=np.linalg.norm(np.array(center) - 63.5),
            p01=np.percentile(thumb, 1),
            p99=np.percentile(thumb, 99),
            gradient=np.mean([np.abs(np.diff(a[::2, ::2, ::2], axis=i)).mean() for i in range(3)]),
        )
    except Exception as exc:
        record["error"] = str(exc) or type(exc).__name__
    return record, thumb


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    scans = pd.concat(
        [
            pd.read_csv(ROOT / "diagnoses" / f"{name}_labels.csv").assign(cohort=name)
            for name in ["ADNI", "OASIS3"]
        ],
        ignore_index=True,
    )
    # Persist each chunk, including its source signatures, across interrupted runs.
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)
    order = sorted(range(0, len(scans), 200), key=lambda i: abs(i - 3000))
    with ProcessPoolExecutor(9) as pool:
        for start in order:
            paths = scans.processed_path.iloc[start : start + 200].tolist()
            stamp = [(p, Path(p).stat().st_mtime_ns, Path(p).stat().st_size) for p in paths]
            key = hashlib.sha256(Path(__file__).read_bytes() + repr(stamp).encode()).hexdigest()
            folder = cache / key
            folder.mkdir(exist_ok=True)
            if not (folder / "done").exists():
                rows, thumbs = zip(*pool.map(inspect, paths, chunksize=2))
                pd.DataFrame(rows).to_csv(folder / "qc.csv", index=False)
                np.save(folder / "thumbs.npy", np.stack(thumbs))
                (folder / "done").touch()
            print(start, len(paths), flush=True)
            scans.loc[start : start + len(paths) - 1, "cache"] = key
    preview = np.lib.format.open_memmap(
        OUT / "previews.npy", mode="w+", dtype="float32", shape=(len(scans), 32, 32, 32)
    )
    records = []
    for key, d in scans.groupby("cache", sort=False):
        records.append(pd.read_csv(cache / key / "qc.csv"))
        preview[d.index] = np.load(cache / key / "thumbs.npy")
    preview.flush()
    qc = pd.concat(records, ignore_index=True)
    assert qc.processed_path.equals(scans.processed_path)
    qc.to_csv(OUT / "image_checks.csv", index=False)


if __name__ == "__main__":
    main()
