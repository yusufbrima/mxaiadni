"""Apply the locked MRI pipeline to all labelled native scans, independently of predictors."""

import csv
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mxai.data import preprocess_miriad as pipeline

if os.getenv("NACC_GPU"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

root = Path("/mnt/adni/NACC/202609")
pipeline.OUT = root / "processed_gpu"


def process(row):
    if shutil.disk_usage(root).free < 15 * 2**30:
        raise RuntimeError("Disk reserve reached")
    if os.getenv("NACC_GPU"):
        from mxai.data import adni_preprocess as pre

        assert any(d.device_type == "GPU" for d in pre.extractor.sess.list_devices())
    try:
        return pipeline.process({"MR ID": row["image"], "path": str(root / row["nifti"])})
    except Exception as e:
        return "error " + str(e).replace("\n", " ")[:300]


if __name__ == "__main__":
    os.umask(0o077)
    assert root.parents[1].is_mount()
    pipeline.OUT.mkdir(exist_ok=True)
    with (root / "manifests/harmonized_labeled.csv").open(newline="") as manifest:
        rows = list(csv.DictReader(manifest))
    assert len(rows) == 7692 and len({r["image"] for r in rows}) == 7692
    import random

    random.Random(42).shuffle(rows)
    if "test" in sys.argv:
        from mxai.data import adni_preprocess as pre

        assert pre.tf.config.list_physical_devices("GPU") or not os.getenv("NACC_GPU")
        import numpy as np

        vol = pre.sitk.ReadImage(str(root / rows[0]["nifti"]), pre.sitk.sitkFloat32)
        x = pre.sitk.GetArrayFromImage(vol).transpose(2, 1, 0)
        print("GPU test", pre.extractor.sess.list_devices())
        for _ in range(2):
            t = time.monotonic()
            prob = pre.extractor.run(x)
            assert np.isfinite(prob).all() and (prob > 0.3).any()
            np.save(
                root / ("mask_gpu.npy" if os.getenv("NACC_GPU") else "mask_cpu.npy"), prob > 0.3
            )
            print("DeepBrain seconds", time.monotonic() - t, "mask voxels", int((prob > 0.3).sum()))
        sys.exit()
    if "extra" in sys.argv:
        # Help the forward queue from its far end. Leave a large gap to
        # avoid racing the five workers as they approach completed files.
        with (root / "extra.tsv").open("a", buffering=1) as f:
            for i in reversed(range(len(rows))):
                target = pipeline.OUT / (rows[i]["image"] + ".nii")
                if target.is_file():
                    continue
                if i < 100 or (pipeline.OUT / (rows[i - 100]["image"] + ".nii")).exists():
                    break
                status = process(rows[i])
                print(rows[i]["image"], status, sep="\t", file=f)
                print(time.strftime("%F %T"), i, status, flush=True)
        sys.exit()
    with ProcessPoolExecutor(5) as pool, (root / "processing_gpu.tsv").open("a", buffering=1) as f:
        for i, (r, status) in enumerate(zip(rows, pool.map(process, rows)), 1):
            print(r["image"], status, sep="\t", file=f)
            if i <= 5 or i % 10 == 0:
                print(time.strftime("%F %T"), i, len(rows), status, flush=True)
            if i == 5 and not any(pipeline.OUT.glob("I*.nii")):
                raise RuntimeError("pilot failed")
