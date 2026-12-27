"""Run after compare_reference.py on the training GPU."""

import hashlib
from unittest import SkipTest, TestCase

import numpy as np
import pandas as pd
import torch

from mxai.config import RESULTS_DIR

if not (RESULTS_DIR / "revision/foundation/schema.json").is_file():
    raise SkipTest("Integration tests require the local foundation data and trained models")

from mxai.data.foundation_data import FoundationDataset
from mxai.models.clinical_encoder import TASKS
from mxai.models.medicalnet_vision import load_vision
from mxai.models.model import MultimodalADNI
from mxai.models.sfcn_ukb import OUT


class Transfer(TestCase):
    def test_integration(self):
        d = FoundationDataset.for_clinical("train", scope="fold_0")
        va = FoundationDataset.for_clinical("val", scope="fold_0")
        batch = next(iter(torch.utils.data.DataLoader(va, batch_size=4)))
        x, t = [b.cuda() for b in batch[:2]]
        for name in ("sfcn", "dense121"):
            with self.assertRaises(ValueError):
                load_vision(name, scope="fold_0", training_sessions=va.df.session)
            model = load_vision(name, scope="fold_0", training_sessions=d.df.session).cuda()
            pred = pd.read_csv(OUT / name / "CN_MCI_Dementia" / "fold_0_predictions.csv")
            saved = pred.set_index("session").loc[
                va.df.session.iloc[:4], ["p_CN", "p_MCI", "p_Dementia"]
            ]
            with torch.no_grad():
                emb = model.encoder(x)
                self.assertEqual(emb.shape, (4, 128))
                p = model.head(emb).softmax(1).cpu().numpy()
                print(name, "largest probability difference", abs(p - saved.values).max())
                np.testing.assert_allclose(p, saved.values, atol=0.005)
            for fusion in ("concat", "cross_attn"):
                net = MultimodalADNI.from_pretrained_branches(d, depth=name, fusion=fusion).cuda()
                net.train()
                self.assertFalse(net.imaging.backbone.training)
                self.assertFalse(any(p.requires_grad for p in net.imaging.parameters()))
                with torch.no_grad():
                    torch.testing.assert_close(emb, net.imaging(x))
                net.imaging.set_stage("projection")
                logits = net(x, t)
                self.assertEqual(logits.shape, (4, 3))
                logits.square().mean().backward()
                g = net.imaging.projection.net[1].weight.grad
                self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)

    def test_artifacts(self):
        d = pd.read_csv(OUT / "index.csv")
        for name in ("sfcn", "dense121"):
            for classes in TASKS:
                folder = OUT / name / "_".join(classes)
                eligible = d[d.Group.isin(classes)]
                seen = []
                for scope in ["holdout", "development", *[f"fold_{i}" for i in range(5)]]:
                    tr = eligible
                    if scope == "holdout":
                        tr = eligible[eligible.split == "train"]
                    elif scope.startswith("fold_"):
                        tr = eligible[eligible.fold != int(scope[-1])]
                    item = torch.load(folder / f"{scope}.pt", map_location="cpu", weights_only=True)
                    digest = hashlib.sha256("\n".join(sorted(tr.session)).encode()).hexdigest()
                    self.assertEqual(item["training_digest"], digest)
                    if name == "sfcn":
                        s = pd.read_csv(folder / f"{scope}_search.csv")
                        self.assertEqual(len(s), 24 * (5 if scope == "development" else 3))
                        self.assertTrue(np.isfinite(s.values).all())
                    if scope != "development":
                        pred = pd.read_csv(folder / f"{scope}_predictions.csv")
                        self.assertTrue(set(tr.subject_id).isdisjoint(pred.subject_id))
                        self.assertCountEqual(pred.session, eligible.drop(tr.index).session)
                        np.testing.assert_allclose(
                            pred[["p_" + c for c in classes]].sum(axis=1), 1, atol=1e-5
                        )
                        if scope.startswith("fold_"):
                            seen.extend(pred.session)
                self.assertCountEqual(seen, eligible.session)
