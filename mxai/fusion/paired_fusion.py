"""Frozen SFCN and clinical branches with an independently trainable fusion head."""

import torch
from torch import nn
from mxai.models.clinical_encoder import FEATURES, load_clinical, ROOT
from mxai.models.medicalnet_vision import load_vision

OUT = ROOT.parent / "paired_fusion"


class PairedFusion(nn.Module):
    def __init__(self, classes, scope, sessions):
        super().__init__()
        self.vision = load_vision("sfcn_tuned", classes, scope, training_sessions=sessions)
        self.clinical = load_clinical(classes, scope, training_sessions=sessions)
        for branch in (self.vision, self.clinical):
            branch.requires_grad_(False).eval()
        self.joint = nn.Sequential(
            nn.Linear(128 + 64 + 2, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, len(classes))
        )

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        self.clinical.eval()
        return self

    def fuse(self, vision, clinical, present=None, modality_dropout=0.0):
        """Mask columns are MRI and clinical. Drop at most one available branch."""
        if not 0 <= modality_dropout <= 1:
            raise ValueError("Invalid dropout probability")
        mask = (
            vision.new_ones((len(vision), 2), dtype=torch.bool)
            if present is None
            else present.to(vision.device, torch.bool).clone()
        )
        if mask.shape != (len(vision), 2) or not mask.any(1).all():
            raise ValueError("Each session needs at least one modality")
        if self.training and modality_dropout:
            rows = mask.all(1) & (torch.rand(len(mask), device=mask.device) < modality_dropout)
            cols = torch.randint(2, (len(mask),), device=mask.device)
            mask[rows, cols[rows]] = False
        parts = [
            nn.functional.layer_norm(x, (x.size(1),)).masked_fill(~mask[:, i : i + 1], 0)
            for i, x in enumerate((vision, clinical))
        ]
        return self.joint(torch.cat([*parts, mask.to(vision.dtype)], 1))

    def forward(self, image=None, tabular=None, present=None, modality_dropout=0.0):
        if image is None and tabular is None:
            raise ValueError("Missing both modalities")
        if image is None or tabular is None:
            x = image if tabular is None else tabular
            available = x.new_tensor(
                [image is not None, tabular is not None], dtype=torch.bool
            ).expand(len(x), 2)
            present = available if present is None else available & present.to(available)
        v = (
            self.vision.encoder(image)
            if image is not None
            else tabular.new_zeros(len(tabular), 128)
        )
        c = (
            self.clinical.encoder(tabular)
            if tabular is not None
            else image.new_zeros(len(image), 64)
        )
        return self.fuse(v, c, present, modality_dropout)


def load_paired(classes, scope="development", root=OUT):
    data = torch.load(
        root / "_".join(classes) / f"{scope}.pt", map_location="cpu", weights_only=True
    )
    if (
        tuple(data["classes"]) != tuple(classes)
        or data["scope"] != scope
        or data["features"] != FEATURES
    ):
        raise ValueError("Incompatible fusion checkpoint")
    model = PairedFusion(classes, scope, data["sessions"])
    model.load_state_dict(data["state"])
    return model.eval()
