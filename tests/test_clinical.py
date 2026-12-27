"""Integration checks for trained clinical models and multimodal transfer."""

import unittest
from unittest import SkipTest

import numpy as np
import pandas as pd
import torch

from mxai.config import RESULTS_DIR

if not (RESULTS_DIR / "revision/foundation/schema.json").is_file():
    raise SkipTest("Integration tests require the local foundation data and trained models")

from mxai.data.foundation_data import FoundationDataset
from mxai.models.clinical_encoder import FEATURES, OUT, TASKS, load_clinical
from mxai.models.model import MultimodalADNI


class Transfer(unittest.TestCase):
    def test_real_fusion(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        d = FoundationDataset.for_clinical("train", scope="fold_0")
        imgs, tab, _ = next(iter(torch.utils.data.DataLoader(d, batch_size=2)))
        imgs, tab = imgs.to(device), tab.to(device)
        reference = load_clinical(scope="fold_0").to(device)
        for strategy in ("concat", "cross_attn"):
            model = MultimodalADNI.from_clinical(d, fusion=strategy).to(device)
            model.train()
            self.assertFalse(model.tabular.training)
            self.assertFalse(any(p.requires_grad for p in model.tabular.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(
                    model.tabular(tab), reference.encoder(tab), rtol=0, atol=0
                )
            model.imaging.requires_grad_(False)
            model.set_clinical_frozen(False)
            self.assertTrue(model.tabular.training)
            logits = model(imgs, tab)
            self.assertEqual(tuple(logits.shape), (2, 3))
            self.assertTrue(torch.isfinite(logits).all())
            logits.square().mean().backward()
            norm = sum(p.grad.abs().sum().item() for p in model.tabular.parameters())
            self.assertGreater(norm, 0.0)
            self.assertTrue(np.isfinite(norm))
            del model, logits

    def test_guards(self):
        d = FoundationDataset.for_clinical("train", scope="fold_0")
        with self.assertRaises(ValueError):
            load_clinical(scope="fold_1", training_sessions=d.df.session)
        with self.assertRaises(ValueError):
            FoundationDataset.for_clinical("val", scope="development")
        with self.assertRaises(ValueError):
            MultimodalADNI.from_clinical(FoundationDataset("train"))

    def test_all_models(self):
        for classes in TASKS:
            folder = OUT / "_".join(classes)
            seen = set()
            for scope in ["holdout", "development", *[f"fold_{i}" for i in range(5)]]:
                tr = FoundationDataset.for_clinical("train", classes=classes, scope=scope)
                model = load_clinical(classes, scope, training_sessions=tr.df.session)
                self.assertEqual(tr.features, FEATURES)
                np.testing.assert_allclose(
                    model.encoder.median.numpy(), tr.df[FEATURES].median().values, rtol=1e-5
                )
                with torch.no_grad():
                    self.assertEqual(model.encoder(tr.x).shape, (len(tr), 64))
                    self.assertTrue(torch.isfinite(model(tr.x)).all())
                hist = pd.read_csv(folder / f"{scope}_search.csv")
                self.assertEqual(len(hist), 24 * (5 if scope == "development" else 3))
                self.assertTrue(np.isfinite(hist.to_numpy()).all())
                if scope == "development":
                    all_dev = set(tr.df.session)
                    continue
                va = FoundationDataset.for_clinical("val", classes=classes, scope=scope)
                self.assertTrue(set(va.df.subject_id).isdisjoint(tr.df.subject_id))
                pred = pd.read_csv(folder / f"{scope}_predictions.csv").set_index("session")
                self.assertEqual(set(pred.index), set(va.df.session))
                expected = pred.loc[va.df.session, ["p_" + c for c in classes]]
                with torch.no_grad():
                    np.testing.assert_allclose(model(va.x).softmax(1).numpy(), expected, atol=2e-6)
                if scope.startswith("fold_"):
                    self.assertTrue(seen.isdisjoint(va.df.session))
                    seen.update(va.df.session)
            self.assertEqual(seen, all_dev)
