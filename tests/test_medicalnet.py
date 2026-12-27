"""Checkpoint, partition, MRI feature parity and transfer checks."""

import hashlib
import json
from unittest import SkipTest, TestCase

import numpy as np
import pandas as pd
import torch

from mxai.config import RESULTS_DIR

if not (RESULTS_DIR / "revision/foundation/schema.json").is_file():
    raise SkipTest("Integration tests require the local foundation data and trained models")

from mxai.data.foundation_data import FoundationDataset
from mxai.models.clinical_encoder import TASKS
from mxai.models.medicalnet_vision import OUT, RELEASES, ROOT, load_vision
from mxai.models.model import MultimodalADNI


class Transfer(TestCase):
    def test_integration(self):
        d = FoundationDataset.for_clinical("train", scope="fold_0")
        va = FoundationDataset.for_clinical("val", scope="fold_0")
        with self.assertRaises(ValueError):
            load_vision(18, scope="fold_0", training_sessions=va.df.session)
        batch = next(iter(torch.utils.data.DataLoader(va, batch_size=8)))
        x, t = [b.cuda() for b in batch[:2]]
        for depth in RELEASES:
            standalone = load_vision(depth, scope="fold_0", training_sessions=d.df.session).cuda()
            pred = pd.read_csv(
                OUT / f"r{depth}" / "CN_MCI_Dementia" / "optimized" / "fold_0_predictions.csv"
            )
            saved = pred.set_index("session").loc[
                va.df.session.iloc[:8], ["p_CN", "p_MCI", "p_Dementia"]
            ]
            with torch.no_grad():
                emb = standalone.encoder(x)
                self.assertEqual(emb.shape, (8, 128))
                p = standalone.head(emb).softmax(1).cpu().numpy()
                print(
                    "Largest online vs cached probability difference",
                    depth,
                    abs(p - saved.values).max(),
                )
                np.testing.assert_allclose(p, saved.values, atol=0.005)
            for strategy in ("concat", "cross_attn"):
                model = MultimodalADNI.from_pretrained_branches(
                    d, depth=depth, fusion=strategy
                ).cuda()
                model.train()
                with torch.no_grad():
                    torch.testing.assert_close(emb, model.imaging(x), atol=0, rtol=0)
                self.assertFalse(any(p.requires_grad for p in model.imaging.parameters()))
                self.assertFalse(model.tabular.training)
                model.imaging.set_stage("layer4")
                self.assertFalse(model.imaging.backbone.layer4[0].bn1.training)
                logits = model(x, t)
                self.assertEqual(logits.shape, (8, 3))
                self.assertTrue(torch.isfinite(logits).all())
                logits.square().mean().backward()
                g = model.imaging.backbone.layer4[0].conv1.weight.grad
                self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)
                self.assertIsNone(model.imaging.backbone.conv1.weight.grad)
                del model, logits

    def test_artifacts(self):
        index = pd.read_csv(OUT / "index.csv")
        manifest = pd.read_csv(ROOT / "manifest.csv")
        pd.testing.assert_frame_equal(
            index, manifest.loc[manifest.fold.ge(0), index.columns].reset_index(drop=True)
        )
        self.assertTrue(
            index.subject_id.nunique() == 567
            and index.groupby("subject_id").fold.nunique().max() == 1
        )
        choices = pd.read_csv(OUT / "backbone_choices.csv")
        both = pd.read_csv(OUT / "optimized.csv")
        self.assertEqual(len(both), 56)
        for classes in TASKS:
            task = "_".join(classes)
            eligible = index[index.Group.isin(classes)]
            for n in RELEASES:
                seen = set()
                folder = OUT / f"r{n}" / task
                for scope in ["holdout", "development", *[f"fold_{f}" for f in range(5)]]:
                    if scope == "development":
                        tr = eligible
                    elif scope == "holdout":
                        tr = eligible[eligible.split == "train"]
                    else:
                        tr = eligible[eligible.fold != int(scope[-1])]
                    checks = choices[choices.task.eq(task) & choices.scope.eq(scope)]
                    scores = both[both.task.eq(task) & both.scope.eq(scope)]
                    self.assertEqual(len(checks), 1)
                    self.assertAlmostEqual(checks.inner_score.item(), scores.inner_score.max())
                    optimized = folder / "optimized"
                    entry = torch.load(
                        optimized / f"{scope}.pt", weights_only=True, map_location="cpu"
                    )
                    self.assertEqual(
                        entry["training_digest"],
                        hashlib.sha256("\n".join(sorted(tr.session)).encode()).hexdigest(),
                    )
                    self.assertEqual("layer4" in entry, entry["finetune_steps"] > 0)
                    record = json.loads((optimized / f"{scope}.json").read_text())
                    for path, size in [(folder, 24), (optimized, 3)]:
                        search = pd.read_csv(path / f"{scope}_search.csv")
                        self.assertEqual(len(search), size * (5 if scope == "development" else 3))
                        self.assertTrue(np.isfinite(search.to_numpy()).all())
                        cols = ["recipe", "steps"] if size == 24 else ["finetune"]
                        means = (
                            search.groupby(cols)[["accuracy", "balanced_accuracy", "macro_f1"]]
                            .mean()
                            .mean(axis=1)
                        )
                        key = (
                            (record["recipe"], record["steps"])
                            if size == 24
                            else record["finetune"]
                        )
                        self.assertAlmostEqual(means.loc[key], means.max())
                    if scope == "development":
                        continue
                    pred = pd.read_csv(optimized / f"{scope}_predictions.csv")
                    self.assertTrue(set(tr.subject_id).isdisjoint(pred.subject_id))
                    self.assertEqual(set(pred.session), set(eligible.session) - set(tr.session))
                    p = pred[["p_" + c for c in classes]].to_numpy()
                    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)
                    self.assertTrue(np.array_equal(np.array(classes)[p.argmax(1)], pred.prediction))
                    self.assertAlmostEqual(
                        (pred.prediction == pred.Group).mean(), record["accuracy"]
                    )
                    if scope.startswith("fold_"):
                        self.assertTrue(seen.isdisjoint(pred.session))
                        seen.update(pred.session)
                self.assertEqual(seen, set(eligible.session))
