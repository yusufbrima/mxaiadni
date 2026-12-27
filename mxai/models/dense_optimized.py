"""Trainable DenseNet-121 MRI encoder and split-checked inference."""

from torch import nn
from torch.nn import functional as F
import torch
from mxai.models.sfcn_ukb import OUT


class DenseEncoder(nn.Module):
    embed_dim = 128

    def __init__(self, params):
        super().__init__()
        from monai.networks.nets import DenseNet121

        self.backbone = DenseNet121(
            spatial_dims=3, in_channels=1, out_channels=3, dropout_prob=params["dropout"]
        ).features
        self.multiscale = params["pool"] == "multiscale"
        self.resolution = params["resolution"]
        self.projection = nn.Sequential(
            nn.Dropout(params["dropout"]),
            nn.Linear(1536 if self.multiscale else 1024, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.set_stage("full")

    def set_stage(self, stage):
        if stage not in ("full", "projection", "frozen"):
            raise ValueError("Expected full, projection or frozen")
        self.stage = stage
        self.backbone.requires_grad_(stage == "full")
        self.projection.requires_grad_(stage != "frozen")
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.train(mode and self.stage == "full")
        self.projection.train(mode and self.stage != "frozen")
        return self

    def forward(self, x):
        if x.shape[-3:] != (self.resolution,) * 3:
            if x.shape[-3:] != (128,) * 3:
                raise ValueError("Expected foundation or selected resolution")
            x = (
                F.avg_pool3d(x.float(), 2)
                if self.resolution == 64
                else F.interpolate(x.float(), size=96, mode="trilinear", align_corners=False)
            )
        x = x.half().float().contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", enabled=x.is_cuda, dtype=torch.bfloat16):
            for key, layer in self.backbone.named_children():
                x = layer(x)
                if key == "transition3" and self.multiscale:
                    mid = x.mean((2, 3, 4))
            final = F.relu(x).mean((2, 3, 4))
            v = torch.cat([mid, final], 1) if self.multiscale else final
        return self.projection(v.float())


def classifier(params, n):
    net = nn.Sequential()
    net.add_module("encoder", DenseEncoder(params))
    net.add_module("head", nn.Linear(128, n))
    return net


def load_dense(classes, scope, sessions):
    path = OUT / "dense_tuned" / "_".join(classes) / f"{scope}.pt"
    item = torch.load(path, map_location="cpu", weights_only=True)
    if (item["classes"], item["scope"], item["sessions"]) != (list(classes), scope, sessions):
        raise ValueError("Incompatible DenseNet checkpoint or training split")
    model = classifier(item["params"], len(classes))
    model.load_state_dict(item["state"])
    model.encoder.set_stage("frozen")
    return model.eval()
