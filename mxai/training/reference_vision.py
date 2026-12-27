"""Frozen reference backbones with optional projection fine-tuning."""

import hashlib
import pandas as pd
import torch
from torch import nn
from mxai.models.medicalnet_vision import ROOT, Projection
from mxai.models.sfcn_ukb import UKBSFCN, OUT, DIMS, SHA, descriptors


def dense():
    from monai.networks.nets import DenseNet121

    return DenseNet121(spatial_dims=3, in_channels=1, out_channels=3, dropout_prob=0.2)


class ReferenceEncoder(nn.Module):
    embed_dim = 128

    def __init__(self, name, backbone, params):
        super().__init__()
        self.name = name
        self.backbone = backbone.requires_grad_(False)
        width = DIMS[params["mode"]] if name == "sfcn" else 1024
        self.projection = Projection(params["mode"], params["dropout"], width)
        self.set_stage("frozen")

    def set_stage(self, stage):
        if stage not in ("projection", "frozen"):
            raise ValueError("Reference models support frozen or projection")
        self.stage = stage
        self.projection.requires_grad_(stage == "projection")
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.projection.train(mode and self.stage == "projection")
        return self

    def forward(self, x):
        if self.name == "sfcn":
            features = descriptors(*self.backbone(x))[self.projection.mode]
        else:
            x = nn.functional.avg_pool3d(x.float(), 2).half().float()
            if x.is_cuda:
                x = x.contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast("cuda", enabled=x.is_cuda, dtype=torch.bfloat16):
                features = self.backbone(x).float()
        return self.projection(features)


def load_reference(name, classes, scope, training_sessions):
    d = pd.read_csv(ROOT / "manifest.csv")
    tr = d[d.fold.ge(0)]
    if scope == "holdout":
        tr = tr[tr.split == "train"]
    elif scope.startswith("fold_"):
        tr = tr[tr.fold != int(scope[-1])]
    expected = sorted(tr[tr.Group.isin(classes)].session)
    if training_sessions is not None and sorted(training_sessions) != expected:
        raise ValueError("Reference training sessions do not match")
    if name == "dense_tuned":
        from mxai.models.dense_optimized import load_dense

        return load_dense(classes, scope, expected)
    tuned = name == "sfcn_tuned"
    if tuned:
        name = "sfcn"
    folder = OUT / name
    task = folder / "_".join(classes)
    path = task / "optimized" if tuned else task
    item = torch.load(path / f"{scope}.pt", map_location="cpu", weights_only=True)
    if (item["depth"], tuple(item["classes"]), item["scope"]) != (name, classes, scope):
        raise ValueError("Reference model metadata mismatch")
    digest = hashlib.sha256("\n".join(expected).encode()).hexdigest()
    if digest != item["training_digest"]:
        raise ValueError("Reference training sessions do not match")
    if name == "sfcn":
        if item["sha"] != SHA:
            raise ValueError("Incompatible SFCN weights")
        backbone = UKBSFCN()
        if tuned:
            if bool(item["finetune_steps"]) != ("tail" in item):
                raise ValueError("Inconsistent SFCN fine-tuning metadata")
            if "tail" in item:
                backbone.feature_extractor[4:].load_state_dict(item["tail"])
    else:
        path = folder / f"{scope}.pt"
        entry = torch.load(path, map_location="cpu", weights_only=True)
        if (
            entry["sessions"] != sorted(tr.session)
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha"]
        ):
            raise ValueError("DenseNet training split or weights mismatch")
        net = dense()
        net.load_state_dict(entry["state"])
        backbone = nn.Sequential(net.features, net.class_layers[:-1])
    model = nn.Sequential()
    model.add_module("encoder", ReferenceEncoder(name, backbone, item["params"]))
    model.add_module("head", nn.Linear(128, len(classes)))
    model.encoder.projection.load_state_dict(item["projection"])
    model.head.load_state_dict(item["head"])
    return model.eval()
