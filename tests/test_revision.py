import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch

from mxai.evaluation.evaluation import cluster_draws, evaluate_scans


class RevisionTests(unittest.TestCase):
    def test_clusters(self):
        for w in cluster_draws(["A", "B", "A", "C"], 100, 42):
            self.assertEqual(w[0], w[2])
            self.assertEqual(w[0] + w[1] + w[3], 3)

    def test_imbalance(self):
        df = pd.DataFrame(dict(id=[1, 1, 2, 3], Group=["CN"] * 3 + ["AD"]))
        with TemporaryDirectory() as d:
            r = evaluate_scans(
                df,
                "id",
                ["CN", "AD"],
                [0, 0, 0, 1],
                [0] * 4,
                [[0.8, 0.2]] * 4,
                "dummy",
                Path(d) / "test_results.csv",
                n_bootstrap=50,
            ).set_index("Metric")
            self.assertEqual(r.loc["Majority Accuracy", "Point_Est"], 0.75)
            self.assertEqual(r.loc["Balanced Accuracy", "Point_Est"], 0.5)
            self.assertEqual(r.loc["AUROC", "Point_Est"], 0.5)
            self.assertLess(r.loc["AUROC", "Valid_Draws"], 50)

    def test_resume_and_best(self):
        import mxai.training.multimodal_trainer as m

        def step(model, *args, **kwargs):
            with torch.no_grad():
                model.weight.add_(1)
            return 0.0, [], []

        net = torch.nn.Linear(1, 1, bias=False)
        net.weight.data.zero_()
        with (
            TemporaryDirectory() as d,
            patch.object(m, "DEVICE", "cpu"),
            patch.object(m, "run_epoch", step),
            patch.object(m, "evaluate", side_effect=[(0.0, f, [], []) for f in [0.9, 0.5, 0.3]]),
        ):
            path = Path(d) / "test.pt"
            for count in [2, 3]:
                m.train(net, [], [], epochs=count, checkpoint_path=path)
                saved = torch.load(path, weights_only=True)
                self.assertEqual(net.weight.item(), 1)
                self.assertEqual(saved["best_epoch"], 1)
                self.assertEqual(saved["best_state_dict"]["weight"].item(), 1)
                self.assertEqual(saved["model_state_dict"]["weight"].item(), count)
