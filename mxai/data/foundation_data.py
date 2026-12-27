"""Load frozen, preprocessed tables with an explicit feature allowlist and target order."""

import json
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset
from mxai.config import RESULTS_DIR


class FoundationDataset(Dataset):
    @classmethod
    def for_clinical(
        cls,
        split,
        *,
        scope="holdout",
        classes=None,
        modality="multi",
        transform=None,
        root=RESULTS_DIR / "revision" / "foundation",
    ):
        """Original-unit inputs for ClinicalEncoder, which includes fitted preprocessing."""
        from mxai.models.clinical_encoder import TASKS

        classes = TASKS[0] if classes is None else tuple(classes)
        if classes not in TASKS:
            raise ValueError("Choose a supported clinical task in schema order")
        fold = None
        if scope.startswith("fold_") and scope in [f"fold_{i}" for i in range(5)]:
            fold = int(scope[-1])
        elif scope == "development":
            if split not in ("train", "test", "external"):
                raise ValueError("Development pretraining includes the original validation set")
        elif scope != "holdout":
            raise ValueError("Unknown pretraining scope")
        dataset = cls(
            split, fold=fold, classes=classes, modality=modality, transform=transform, root=root
        )
        raw = pd.read_csv(root / "manifest.csv")
        if scope == "development" and split == "train":
            selected = raw[raw.fold.ge(0) & raw.Group.isin(classes)].copy()
        else:
            selected = raw.set_index("session", drop=False).loc[dataset.df.session].copy()
            if not np.array_equal(selected.Group, dataset.df.Group):
                raise ValueError("Manifest label mismatch")
        dataset.df = selected.reset_index(drop=True)
        dataset.y = torch.as_tensor(
            pd.Index(classes).get_indexer(dataset.df.Group), dtype=torch.long
        )
        dataset.x = torch.tensor(dataset.df[dataset.features].to_numpy(dtype="float32"))
        dataset.clinical_scope = scope
        dataset.split = split
        return dataset

    def __init__(
        self,
        split,
        *,
        fold=None,
        panel="all",
        modality="multi",
        classes=None,
        transform=None,
        root=RESULTS_DIR / "revision" / "foundation",
    ):
        if fold is not None and (fold not in range(5) or split not in ("train", "val")):
            raise ValueError("Folds 0-4 expose train and val only")
        if split not in ("train", "val", "test", "external") or modality not in (
            "multi",
            "tabular",
            "vision",
        ):
            raise ValueError("Unknown split or modality")
        if split != "train" and transform is not None:
            raise ValueError("Only training images may be augmented")
        schema = json.loads((root / "schema.json").read_text())
        self.features = schema["features"][panel]
        self.classes = [c for c in schema["classes"] if classes is None or c in classes]
        if len(self.classes) < 2 or (classes is not None and set(classes) != set(self.classes)):
            raise ValueError("Choose at least two known clinical stages")
        folder = root / ("holdout" if fold is None else f"fold_{fold}")
        df = pd.read_csv(folder / f"{split}.csv")
        self.df = df[df.Group.isin(self.classes)].reset_index(drop=True)
        self.y = torch.as_tensor(
            pd.Index(self.classes).get_indexer(self.df.Group), dtype=torch.long
        )
        self.x = torch.tensor(self.df[self.features].to_numpy(dtype="float32"))
        self.modality, self.transform = modality, transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        if self.modality == "tabular":
            return self.x[index], self.y[index]
        image = sitk.ReadImage(self.df.processed_path.iloc[index], sitk.sitkFloat32)
        array = sitk.GetArrayFromImage(image)
        if array.shape != (128, 128, 128) or not np.isfinite(array).all():
            raise ValueError("Image differs from audited MRI geometry or intensity requirements")
        tensor = torch.from_numpy(array).unsqueeze(0)
        if self.transform is not None:
            tensor = self.transform(tensor)
        if self.modality == "vision":
            return tensor, self.y[index]
        return tensor, self.x[index], self.y[index]
