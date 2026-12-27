"""Precompute only fixed, evaluation-mode ImageNet-independent features for ADNI development."""

import os

os.environ["OMP_NUM_THREADS"] = "2"
import time
import json
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from mxai.models.medicalnet_vision import MedicalNet, OUT, ROOT
from mxai.training.fetch_medicalnet import RELEASES


class Images:
    def __init__(self, d):
        self.paths = d.processed_path.tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = (
            np.ascontiguousarray(nib.load(self.paths[i]).dataobj, dtype="<f4")
            .transpose(2, 1, 0)
            .copy()
        )
        assert a.shape == (128, 128, 128) and np.isfinite(a).all()
        return torch.from_numpy(a).unsqueeze(0)


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(ROOT / "manifest.csv")
    d = d[d.fold.ge(0)].reset_index(drop=True)
    assert set(d.split) == {"train", "val"} and len(d) == 1835
    nets = {
        n: MedicalNet(n).eval().to(device="cuda", memory_format=torch.channels_last_3d)
        for n in RELEASES
    }
    loader = torch.utils.data.DataLoader(Images(d), batch_size=8, num_workers=5, pin_memory=True)

    def forward(model, x):
        with torch.autocast("cuda", dtype=torch.float16):
            h = model.stem(x)
            z = model.layer4(h)
        return h, z

    bench = []
    x = next(iter(loader)).cuda().contiguous(memory_format=torch.channels_last_3d)
    for n, model in nets.items():
        for bs in [2, 4, 8]:
            forward(model, x[:bs])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(5):
                forward(model, x[:bs])
            torch.cuda.synchronize()
            bench.append(
                dict(
                    depth=n,
                    batch=bs,
                    scans_s=5 * bs / (time.perf_counter() - start),
                    peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                    parameters=sum(p.numel() for p in model.parameters()),
                )
            )
            print(bench[-1], flush=True)
    pd.DataFrame(bench).to_csv(OUT / "throughput.csv", index=False)
    # A single GPU pass per backbone. Layer 3 supports later layer-4 fine-tuning.
    arrays = {
        (n, l): np.lib.format.open_memmap(
            OUT / f"r{n}_layer{l}.npy", mode="w+", dtype="float16", shape=(len(d), *shape)
        )
        for n in nets
        for l, shape in [(3, (256, 8, 8, 8)), (4, (512, 4, 4, 4))]
    }
    i = 0
    for x in loader:
        x = x.cuda().contiguous(memory_format=torch.channels_last_3d)
        for n, model in nets.items():
            for l, y in enumerate(forward(model, x), 3):
                a = y.half().cpu().numpy()
                if not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite feature at batch {i} for depth {n}")
                arrays[n, l][i : i + len(a)] = a
        i += len(x)
        if i % 160 == 0:
            print("processed", i, flush=True)
    assert i == len(d)
    for a in arrays.values():
        a.flush()
    d[["subject_id", "session", "fold", "split", "Group"]].to_csv(OUT / "index.csv", index=False)
    (OUT / "weights.json").write_text(json.dumps(RELEASES))


if __name__ == "__main__":
    main()
