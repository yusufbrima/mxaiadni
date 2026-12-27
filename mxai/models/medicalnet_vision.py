"""MedicalNet transfer to 128-cubed T1 volumes using ResNet classification strides."""

import torch
from torch import nn
from mxai.training.fetch_medicalnet import checkpoint, RELEASES
from mxai.config import RESULTS_DIR

OUT = RESULTS_DIR / "revision" / "medicalnet"
ROOT = RESULTS_DIR / "revision" / "foundation"


class ShortcutA(nn.Module):
    def forward(self, x):
        x = x[:, :, ::2, ::2, ::2]
        return torch.cat([x, torch.zeros_like(x)], dim=1)


class Block(nn.Module):
    def __init__(self, inputs, outputs, kind):
        super().__init__()
        s = 1 if inputs == outputs else 2
        self.conv1 = nn.Conv3d(inputs, outputs, 3, stride=s, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(outputs)
        self.conv2 = nn.Conv3d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(outputs)
        self.downsample = (
            nn.Identity()
            if s == 1
            else (
                ShortcutA()
                if kind == "A"
                else nn.Sequential(
                    nn.Conv3d(inputs, outputs, 1, stride=2, bias=False), nn.BatchNorm3d(outputs)
                )
            )
        )

    def forward(self, x):
        h = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(h)) + self.downsample(x)).relu()


class MedicalNet(nn.Module):
    def __init__(self, depth):
        super().__init__()
        if depth not in (10, 18):
            raise ValueError("Expected ResNet-10 or ResNet-18")
        self.depth = depth
        self.conv1 = nn.Conv3d(1, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.maxpool = nn.MaxPool3d(3, 2, padding=1)
        inputs = 64
        for i, width in enumerate([64, 128, 256, 512], 1):
            blocks = []
            for _ in range(2 if depth == 18 else 1):
                blocks.append(Block(inputs, width, "A" if depth == 18 else "B"))
                inputs = width
            setattr(self, f"layer{i}", nn.Sequential(*blocks))
        weights = torch.load(checkpoint(depth), map_location="cpu", weights_only=True)["state_dict"]
        self.load_state_dict(
            {k.removeprefix("module."): v for k, v in weights.items()}, strict=True
        )

    def stem(self, x):
        h = self.maxpool(self.bn1(self.conv1(x)).relu())
        return self.layer3(self.layer2(self.layer1(h)))

    def forward(self, x):
        return self.layer4(self.stem(x))


def describe(h, z, mode):
    """Pool the two last stage maps. All features are independent per volume."""
    if mode == "global":
        return z.mean((2, 3, 4))
    if mode == "moments":
        return torch.cat(
            [f for v in (h, z) for f in (v.mean((2, 3, 4)), v.std((2, 3, 4), correction=0))], dim=1
        )
    if mode == "regional":
        return nn.functional.adaptive_avg_pool3d(z, 2).flatten(1)
    if mode == "multiscale":
        return torch.cat([nn.functional.adaptive_avg_pool3d(h, 2).flatten(1), z.mean((2, 3, 4))], 1)
    raise ValueError(mode)


DIMS = {"global": 512, "moments": 1536, "regional": 4096, "multiscale": 2560}


class Projection(nn.Module):
    def __init__(self, mode, dropout, input_dim=None):
        super().__init__()
        self.mode = mode
        width = input_dim or DIMS[mode]
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU()
        )

    @torch.no_grad()
    def fit_stats(self, x):
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0, correction=0).clamp_min(0.001))

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-6, 6))


class VisionEncoder(nn.Module):
    embed_dim = 128

    def __init__(self, depth, mode, dropout):
        super().__init__()
        self.backbone = MedicalNet(depth)
        self.projection = Projection(mode, dropout)
        self.set_stage("projection")

    def set_stage(self, stage):
        if stage not in ("frozen", "projection", "layer4", "full"):
            raise ValueError(stage)
        self.stage = stage
        self.projection.requires_grad_(stage != "frozen")
        self.backbone.requires_grad_(stage == "full")
        self.backbone.layer4.requires_grad_(stage in ("layer4", "full"))
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained BatchNorm running statistics fixed during fine-tuning.
        self.backbone.eval()
        self.projection.train(mode and self.stage != "frozen")
        return self

    def from_maps(self, h, z):
        return self.projection(describe(h.float(), z.float(), self.projection.mode))

    def forward(self, x):
        # Coordinate precision with the cached feature pass on the L4.
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            h = self.backbone.stem(x)
            z = self.backbone.layer4(h)
        return self.from_maps(h, z)


class VisionClassifier(nn.Module):
    def __init__(self, depth, mode, dropout, n_classes):
        super().__init__()
        self.encoder = VisionEncoder(depth, mode, dropout)
        self.head = nn.Linear(128, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))


def load_vision(
    depth=18,
    classes=("CN", "MCI", "Dementia"),
    scope="holdout",
    *,
    training_sessions=None,
    optimized=True,
):
    import hashlib
    from mxai.models.clinical_encoder import TASKS

    classes = tuple(classes)
    if classes not in TASKS or scope not in [
        "holdout",
        "development",
        *[f"fold_{i}" for i in range(5)],
    ]:
        raise ValueError("Unknown task, depth or scope")
    if depth in ("sfcn", "dense121", "sfcn_tuned", "dense_tuned"):
        from mxai.training.reference_vision import load_reference

        return load_reference(depth, classes, scope, training_sessions)
    if depth == "selected" and optimized:
        import pandas as pd

        choices = pd.read_csv(OUT / "backbone_choices.csv")
        depth = int(
            choices.loc[
                choices.task.eq("_".join(classes)) & choices.scope.eq(scope), "depth"
            ].item()
        )
    if depth not in RELEASES:
        raise ValueError("Specify 10, 18, selected, sfcn, dense121, sfcn_tuned or dense_tuned")
    folder = OUT / f"r{depth}" / "_".join(classes)
    if optimized:
        folder = folder / "optimized"
    item = torch.load(folder / f"{scope}.pt", weights_only=True, map_location="cpu")
    if (tuple(item["classes"]), item["depth"], item["scope"], item["sha"]) != (
        classes,
        depth,
        scope,
        RELEASES[depth][1],
    ):
        raise ValueError("Incompatible vision checkpoint")
    if training_sessions is not None:
        digest = hashlib.sha256("\n".join(sorted(training_sessions)).encode()).hexdigest()
        if digest != item["training_digest"]:
            raise ValueError("Vision training sessions do not match")
    net = VisionClassifier(depth, item["params"]["mode"], item["params"]["dropout"], len(classes))
    net.encoder.projection.load_state_dict(item["projection"])
    net.head.load_state_dict(item["head"])
    if "layer4" in item:
        net.encoder.backbone.layer4.load_state_dict(item["layer4"])
    return net.eval()
