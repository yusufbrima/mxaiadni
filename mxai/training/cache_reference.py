"""Read only registered development volumes. Cache SFCN descriptors and DenseNet inputs."""

import torch
import numpy as np
import pandas as pd
from mxai.training.cache_medicalnet import Images
from mxai.models.sfcn_ukb import OUT, UKBSFCN, descriptors
from mxai.models.medicalnet_vision import ROOT


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(ROOT / "manifest.csv")
    d = d[d.fold.ge(0)].reset_index(drop=True)
    assert set(d.split) == {"train", "val"} and d.subject_id.nunique() == 567
    model = UKBSFCN().cuda().to(memory_format=torch.channels_last_3d)
    loader = torch.utils.data.DataLoader(Images(d), batch_size=4, num_workers=6, pin_memory=True)
    cache = np.lib.format.open_memmap(
        OUT / "dense_inputs.npy", mode="w+", dtype="float16", shape=(len(d), 1, 64, 64, 64)
    )
    pieces = {}
    i = 0
    for x in loader:
        x = x.cuda()
        cache[i : i + len(x)] = torch.nn.functional.avg_pool3d(x, 2).half().cpu().numpy()
        for mode, v in descriptors(*model(x)).items():
            assert torch.isfinite(v).all()
            pieces.setdefault(mode, []).append(v.cpu())
        i += len(x)
        if i % 160 == 0:
            print(i, flush=True)
    assert i == len(d)
    cache.flush()
    for mode, blocks in pieces.items():
        a = torch.cat(blocks).numpy()
        print(mode, a.shape, a.std(), flush=True)
        np.save(OUT / f"sfcn_{mode}.npy", a)
    d[["subject_id", "session", "fold", "split", "Group"]].to_csv(OUT / "index.csv", index=False)


if __name__ == "__main__":
    main()
