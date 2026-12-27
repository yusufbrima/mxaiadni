import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import SimpleITK as sitk

from mxai.data.prepare_images import prepare


class PrepareImages(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.mapping = self.root / "input.csv"
        self.mapping.write_text("subject_id,file_path\n001,scan.nii.gz\n")
        self.source = self.root / "scan.nii.gz"
        self.source.touch()
        self.template = self.root / "template.nii.gz"
        self.template.touch()

    def run_case(self, cohort):
        prepare(
            cohort, self.mapping, self.template, self.root / cohort, self.root / f"{cohort}.csv"
        )

    def test_resume_and_mapping(self):
        def transform(src, template, dest):
            self.assertEqual(src, self.source)
            self.assertEqual(template, self.template)
            sitk.WriteImage(sitk.Image([128] * 3, sitk.sitkUInt8), str(dest))

        for cohort in ("adni", "oasis3"):
            with patch("mxai.data.prepare_images.transform", side_effect=transform) as worker:
                self.run_case(cohort)
                self.run_case(cohort)
                worker.assert_called_once()
            with (self.root / f"{cohort}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["subject_id"], "001")
            self.assertEqual("file_path" in rows[0], cohort == "adni")
            self.assertTrue(Path(rows[0]["processed_path"]).is_file())

    def test_rejects_colliding_filenames_before_writes(self):
        with self.mapping.open("a") as stream:
            stream.write("002,other/scan.nii.gz\n")
        with self.assertRaisesRegex(ValueError, "unique"):
            self.run_case("adni")
        self.assertFalse((self.root / "adni").exists())

    def test_missing_input_fails_before_processing(self):
        self.source.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_case("oasis3")
        self.assertFalse((self.root / "oasis3.csv").exists())
