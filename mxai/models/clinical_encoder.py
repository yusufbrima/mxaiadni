"""Clinical stage classifier and reusable 64-dimensional feature extractor."""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from mxai.config import RESULTS_DIR

ROOT = RESULTS_DIR / "revision" / "foundation"
OUT = ROOT.parent / "clinical_neural"
FEATURES = json.loads((ROOT / "schema.json").read_text())["features"]["all"]
TASKS = [("CN", "MCI", "Dementia"), ("CN", "Dementia"), ("CN", "MCI"), ("MCI", "Dementia")]


class ClinicalEncoder(nn.Module):
    """Input is in original clinical units. Training-only preprocessing travels with the encoder."""

    embed_dim = 64

    def __init__(self, width, bins, dropout, depth, n_features=None):
        super().__init__()
        self.bins = bins
        n = len(FEATURES) if n_features is None else n_features
        self.register_buffer("median", torch.zeros(n))
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))
        self.register_buffer("knots", torch.zeros(n, bins + 1))
        layers = [nn.Linear(n * (bins + 1), width), nn.SiLU(), nn.Dropout(dropout)]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout)])
        layers.append(nn.Linear(width, self.embed_dim))
        self.net = nn.Sequential(*layers)

    @torch.no_grad()
    def fit_transform_stats(self, x):
        if not torch.isfinite(x).any(dim=0).all():
            raise ValueError("Every predictor needs observations in this training split")
        self.median.copy_(torch.nanquantile(x, 0.5, dim=0))
        filled = torch.where(x.isnan(), self.median, x)
        q = torch.quantile(filled, torch.tensor([0.25, 0.5, 0.75], device=x.device), dim=0)
        self.center.copy_(q[1])
        iqr = q[2] - q[0]
        self.scale.copy_(torch.where(iqr > 1e-6, iqr, 1.0))
        if self.bins:
            grid = torch.linspace(0, 1, self.bins + 1, device=x.device)
            self.knots.copy_(torch.quantile((filled - self.center) / self.scale, grid, dim=0).T)

    def transform(self, x):
        z = (torch.where(x.isnan(), self.median, x) - self.center) / self.scale
        if not self.bins:
            return z
        # Cumulative, piecewise-linear encoding. Skip zero-width intervals for tied scores.
        span = self.knots[:, 1:] - self.knots[:, :-1]
        ramp = (z.unsqueeze(-1) - self.knots[:, :-1]) / span.clamp_min(1e-6)
        basis = ramp.clamp(0, 1) * (span > 1e-6)
        return torch.cat([z, basis.flatten(1)], dim=1)

    def forward(self, x):
        return self.net(self.transform(x))


class ClinicalClassifier(nn.Module):
    def __init__(self, params, n_classes, n_features=None):
        super().__init__()
        self.encoder = ClinicalEncoder(
            n_features=n_features, **{k: params[k] for k in ("width", "bins", "dropout", "depth")}
        )
        self.head = nn.Linear(self.encoder.embed_dim, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))


def load_clinical(classes=TASKS[0], scope="holdout", root=OUT, *, training_sessions=None):
    classes = tuple(classes)
    if classes not in TASKS or scope not in [
        "holdout",
        "development",
        *[f"fold_{i}" for i in range(5)],
    ]:
        raise ValueError("Unknown clinical task or training scope")
    record = torch.load(
        Path(root) / "_".join(classes) / f"{scope}.pt", map_location="cpu", weights_only=True
    )
    if (
        record["features"] != FEATURES
        or tuple(record["classes"]) != classes
        or record["scope"] != scope
    ):
        raise ValueError("Incompatible clinical checkpoint")
    if training_sessions is not None:
        digest = hashlib.sha256("\n".join(sorted(training_sessions)).encode()).hexdigest()
        if digest != record["training_digest"]:
            raise ValueError("Clinical pretraining sessions do not match this training split")
    model = ClinicalClassifier(record["params"], len(classes))
    model.load_state_dict(record["state"])
    return model.eval()
