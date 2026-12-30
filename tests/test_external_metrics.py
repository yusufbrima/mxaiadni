"""Synthetic checks for the matched five-predictor comparison."""

import unittest

import numpy as np
import torch
from sklearn.metrics import f1_score

from mxai.evaluation.macro_f1 import macro_interval
from mxai.models.clinical_encoder import ClinicalClassifier


class ExternalMetricsTests(unittest.TestCase):
    def test_feature_width_and_missing_values(self):
        params = dict(width=16, bins=4, dropout=0.0, depth=1)
        for width in (5, 7):
            model = ClinicalClassifier(params, 3, n_features=5 if width == 5 else None)
            x = torch.arange(6 * width, dtype=torch.float32).reshape(6, width)
            x[0, 0] = torch.nan
            model.encoder.fit_transform_stats(x)
            logits = model(x)
            self.assertEqual(logits.shape, (6, 3))
            self.assertTrue(torch.isfinite(logits).all())

    def test_macro_interval_with_repeated_visits(self):
        y = [0, 0, 0, 1, 2]
        pred = [0, 1, 0, 1, 1]
        weights = [[2, 2, 0, 1, 1], [0, 0, 2, 1, 1], [1, 1, 1, 2, 0]]
        scores = [f1_score(y, pred, average="macro", sample_weight=w) for w in weights[:2]]
        expected = [f1_score(y, pred, average="macro"), *np.percentile(scores, [2.5, 97.5])]
        np.testing.assert_allclose(macro_interval(y, pred, weights), expected)
        with self.assertRaisesRegex(ValueError, "all classes"):
            macro_interval(y, pred, weights[2:])
