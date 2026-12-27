"""Check actual SFCN updates and both DenseNet pooling paths."""

from unittest import SkipTest, TestCase

import numpy as np
import pandas as pd
import torch

from mxai.config import RESULTS_DIR

if not (RESULTS_DIR / "revision/foundation/schema.json").is_file():
    raise SkipTest("Integration tests require the local foundation data and trained models")

from mxai.data.foundation_data import FoundationDataset
from mxai.models.medicalnet_vision import load_vision
from mxai.models.model import MultimodalADNI
from mxai.models.sfcn_ukb import OUT


class VisionTuning(TestCase):
    def test_sfcn(self):
        scope = "fold_4"
        data = FoundationDataset.for_clinical("train", scope=scope)
        va = FoundationDataset.for_clinical("val", scope=scope)
        batch = next(iter(torch.utils.data.DataLoader(va, batch_size=4)))
        x, t = [v.cuda() for v in batch[:2]]
        model = load_vision("sfcn_tuned", scope=scope, training_sessions=data.df.session).cuda()
        with torch.no_grad():
            p = model(x).softmax(1).cpu().numpy()
            stored = pd.read_csv(
                OUT / "sfcn" / "CN_MCI_Dementia" / "optimized" / f"{scope}_predictions.csv"
            )
            saved = stored.set_index("session").loc[
                va.df.session.iloc[:4], ["p_CN", "p_MCI", "p_Dementia"]
            ]
            np.testing.assert_allclose(p, saved.values, atol=0.005)
            net = MultimodalADNI.from_pretrained_branches(data, depth="sfcn_tuned").cuda().eval()
            torch.testing.assert_close(model.encoder(x), net.imaging(x))
            self.assertTrue(torch.isfinite(net(x, t)).all())

    def test_dense(self):
        from mxai.training.tune_dense import TASKS, Fit, inner, partition, read_index

        d = read_index(OUT)
        tr, _ = partition(d, "fold_0")
        a, b = next(inner(tr, "fold_0"))
        for size, pool, loss, optimizer, aug in [
            (128, "multiscale", "focal", "SGD", "moderate"),
            (96, "global", "ce", "AdamW", "none"),
        ]:
            params = dict(
                resolution=size,
                pool=pool,
                batch=4,
                loss=loss,
                optimizer=optimizer,
                augmentation=aug,
                dropout=0.2,
                lr=0.0001,
                decay=0.0001,
            )
            fit = Fit(a, b, TASKS[0], params)
            fit.tr = a.drop_duplicates("subject_id").head(4)
            fit.epoch(1)
            fit.model.encoder.set_stage("frozen")
            self.assertFalse(any(p.requires_grad for p in fit.model.encoder.parameters()))
            with torch.no_grad():
                x = fit.batch(torch.tensor(b.index[:16].values))
                self.assertTrue(torch.isfinite(fit.model(x)).all())
