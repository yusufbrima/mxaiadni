import unittest
from unittest.mock import patch

from click.testing import CliRunner

from mxai.cli import cli


class CliTests(unittest.TestCase):
    def test_preview(self):
        cases = [
            ("prepare", "run_foundation.sh"),
            ("train", "multimodal_trainer --experiment 0 --fusion concat"),
            ("train mri --task cn-mci", "vision_trainer --experiment 2"),
            ("train clinical --task mci-ad", "tabular_trainer --experiment 3"),
            ("train --fusion cross-attention", "--fusion cross_attn"),
            ("explain charts --scope pilot", "run_explain.sh charts pilot"),
            ("fusion search", "run_fusion_study.sh"),
            ("intermediate starts", "run_intermediate.sh cache starts"),
            ("dropout evaluate", "run_dropout.sh eval"),
        ]
        with patch("mxai.cli.subprocess.run") as run:
            for cmd, expected in cases:
                with self.subTest(cmd=cmd):
                    result = CliRunner().invoke(cli, ["--dry-run", *cmd.split()])
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertIn(expected, result.output)
            run.assert_not_called()

    def test_invalid_options_do_not_launch(self):
        with patch("mxai.cli.subprocess.run") as run:
            for cmd in [
                "train mri --fusion concat",
                "explain summary --scope full",
                "dropout invalid",
            ]:
                self.assertEqual(CliRunner().invoke(cli, cmd.split()).exit_code, 2)
            run.assert_not_called()

    def test_propagates_failure(self):
        with patch("mxai.cli.subprocess.run") as run:
            run.return_value.returncode = 7
            self.assertEqual(CliRunner().invoke(cli, ["train"]).exit_code, 7)
