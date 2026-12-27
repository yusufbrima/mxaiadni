"""Cache training inputs and frozen SFCN activations without using held-out scans."""

from mxai.training.train_medicalnet import read_index, ROOT
from mxai.models.sfcn_ukb import OUT, UKBSFCN, prepare
from mxai.training.cache_medicalnet import Images
import torch
import numpy as np
import pandas as pd


@torch.no_grad()
def main():
    d = read_index(OUT)
    manifest = pd.read_csv(ROOT / "manifest.csv")
    loader = torch.utils.data.DataLoader(
        Images(manifest[manifest.fold.ge(0)]), batch_size=4, num_workers=5
    )
    stem = (
        UKBSFCN()
        .feature_extractor[:4]
        .eval()
        .to(device="cuda", memory_format=torch.channels_last_3d)
    )
    shapes = {"stem": (256, 10, 12, 10), "128": (1, 128, 128, 128), "96": (1, 96, 96, 96)}
    arrays = {
        k: np.lib.format.open_memmap(
            OUT / f"{k}.tmp.npy", mode="w+", dtype="float16", shape=(len(d), *v)
        )
        for k, v in shapes.items()
    }
    i = 0
    for x in loader:
        x = x.cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            h = stem(prepare(x).contiguous(memory_format=torch.channels_last_3d))
        assert torch.isfinite(h).all()
        sl = slice(i, i + len(x))
        arrays["stem"][sl] = h.cpu().numpy()
        arrays["128"][sl] = x.half().cpu().numpy()
        arrays["96"][sl] = (
            torch.nn.functional.interpolate(x, size=96, mode="trilinear", align_corners=False)
            .half()
            .cpu()
            .numpy()
        )
        i += len(x)
        if i % 200 == 0:
            print(i, flush=True)
    assert i == len(d)
    for k, a in arrays.items():
        a.flush()
        (OUT / f"{k}.tmp.npy").replace(OUT / f"{k}.npy")


if __name__ == "__main__":
    main()
