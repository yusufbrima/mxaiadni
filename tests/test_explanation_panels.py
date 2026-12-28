"""Check illustration selection and clinical attribution using synthetic inputs."""

import unittest
from unittest.mock import patch

import pandas as pd
import torch

from mxai.explainability import explain_panels as panels


class IllustrationTests(unittest.TestCase):
    """Guard the fixed participant ordering independently of model outputs."""

    def test_pilot_order(self) -> None:
        """Only the ADNI MCI and dementia rows move beyond the first pilot participant."""
        cohorts = ["ADNI", "OASIS3", "MIRIAD"]
        pilot = pd.DataFrame(
            [
                (cohort, group, position)
                for cohort in cohorts
                for group in panels.labels(cohort)
                for position in range(1, 9)
            ],
            columns=["cohort", "Group", "position"],
        )
        for cohort, expected in zip(cohorts, [[1, 2, 3], [1, 1, 1], [1, 1]], strict=True):
            with (
                self.subTest(cohort=cohort),
                patch.object(pd, "read_csv", return_value=pilot) as read,
            ):
                rows = panels.cases(cohort)
                read.assert_called_once_with(panels.OUT / "spatial_sample.csv")
                self.assertEqual(rows.position.tolist(), expected)

    def test_linear_shap(self) -> None:
        """A linear model attributes each logit change to the corresponding feature delta."""
        inputs = torch.arange(14, dtype=torch.float32).reshape(2, 7)
        baseline = torch.ones(7)
        weights = torch.arange(21, dtype=torch.float32).reshape(7, 3) / 10
        actual = panels.shap7(lambda x: x @ weights + 2, inputs, baseline)
        torch.testing.assert_close(actual, (inputs - baseline).unsqueeze(-1) * weights)
