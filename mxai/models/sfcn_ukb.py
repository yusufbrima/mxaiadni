"""UK Biobank brain-age SFCN transfer. Source revision and weight digest pinned."""

import hashlib
import subprocess
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from mxai.config import RESULTS_DIR

OUT = RESULTS_DIR / "revision" / "vision_reference"
SOURCE = "https://raw.githubusercontent.com/ha-ha-ha-han/UKBiobank_deep_pretrain/4e56dc1522ac89caadc5c6fc779799ee58c23adc/brain_age/run_20190719_00_epoch_best_mae.p"
WEIGHT = Path.home() / ".cache/adni-sfcn/brain_age.p"
SHA = "f9197c92486a8dba7fd87bb9f2ecc4f42f7c9628b9150d1b95c8a5ac10721ad3"


def prepare(x):
    """Foundation z,y,x order to LAS x,y,z. Approximate MNI 1mm dimensions."""
    if tuple(x.shape[1:]) != (1, 128, 128, 128):
        raise ValueError("Expected one channel with the audited 128-cubed geometry")
    x = x.float().transpose(2, 4).flip(2)
    bg = x[:, :, ::127, ::127, ::127].flatten(2).median(2).values
    x = (x - bg[..., None, None, None]).clamp_min_(0)
    # FOV from the common affine: 152.65 x 188.79 x 158.55 mm.
    x = F.interpolate(x, size=(153, 189, 159), mode="trilinear", align_corners=False)
    # Equivalent mean for a zero-padded 182x218x182 field before the central crop.
    mean = x.sum((2, 3, 4), keepdim=True) / (182 * 218 * 182)
    return F.pad(x / mean.clamp_min(1e-6), (0, 1, 1, 2, 3, 4))


class UKBSFCN(nn.Module):
    def __init__(self):
        super().__init__()
        if not WEIGHT.exists():
            WEIGHT.parent.mkdir(exist_ok=True, parents=True)
            subprocess.run(["curl", "-fsSL", "--retry", "3", SOURCE, "-o", str(WEIGHT)], check=True)
        if hashlib.sha256(WEIGHT.read_bytes()).hexdigest() != SHA:
            raise ValueError("SFCN weight digest mismatch")
        weights = torch.load(WEIGHT, map_location="cpu", weights_only=True)
        self.feature_extractor = nn.Sequential()
        channels = [1, 32, 64, 128, 256, 256, 64]
        for i, (a, b) in enumerate(zip(channels, channels[1:])):
            ops = [nn.Conv3d(a, b, 3 if i < 5 else 1, padding=int(i < 5)), nn.BatchNorm3d(b)]
            if i < 5:
                ops.append(nn.MaxPool3d(2))
            self.feature_extractor.add_module(f"conv_{i}", nn.Sequential(*ops, nn.ReLU()))
        self.classifier = nn.Sequential()
        self.classifier.add_module("conv_6", nn.Conv3d(64, 40, 1))
        self.load_state_dict(
            {k.removeprefix("module."): v for k, v in weights.items()}, strict=True
        )
        del self.classifier
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        v = prepare(x)
        if v.is_cuda:
            v = v.contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", enabled=v.is_cuda, dtype=torch.float16):
            for i in range(5):
                v = self.feature_extractor[i](v)
            z = self.feature_extractor[5](v)
        return v.float(), z.float()


def descriptors(h, z):
    pool = lambda a: F.adaptive_avg_pool3d(a, 2).flatten(1)
    return {
        "global": z.mean((2, 3, 4)),
        "moments": torch.cat(
            [f for v in (h, z) for f in (v.mean((2, 3, 4)), v.std((2, 3, 4), correction=0))], dim=1
        ),
        "regional": pool(z),
        "multiscale": torch.cat([pool(h), z.mean((2, 3, 4))], 1),
    }


DIMS = {"global": 64, "moments": 640, "regional": 512, "multiscale": 2112}
