import unittest
from unittest.mock import patch

from click.testing import CliRunner

from mxai.cli import cli


class CliTests(unittest.TestCase):
    def test_preview(self):
        cases = [
            ("prepare foundation", "run_foundation.sh"),
            ("prepare adni", "mxai.data.prepare_images adni"),
            ("prepare oasis3", "processed_oasis3_file_mapping.csv"),
            ("prepare miriad --miriad-root /tmp/cohort", "MIRIAD_ROOT=/tmp/cohort"),
            ("sweep fusion --task cn-ad --trials 3", "fusion cn-ad --trials 3"),
            ("sweep dense --task three-class", "dense three-class --trials 9"),
            ("sweep clinical --task all", "clinical all"),
            ("sweep tabpfn --task cn-mci", "tabpfn cn-mci"),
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
                "prepare",
                "prepare foundation --template bad",
                "prepare adni --miriad-root /tmp/data",
                "sweep fusion",
                "sweep dense --task all --trials 0",
                "sweep clinical --task all --trials 1",
                "sweep fusion --task cn-ad --output-dir .",
            ]:
                self.assertEqual(CliRunner().invoke(cli, cmd.split()).exit_code, 2)
            run.assert_not_called()

    def test_propagates_failure(self):
        with patch("mxai.cli.subprocess.run") as run:
            run.return_value.returncode = 7
            self.assertEqual(CliRunner().invoke(cli, ["train"]).exit_code, 7)
