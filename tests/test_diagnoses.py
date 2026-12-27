import unittest

import pandas as pd

from mxai.data.reconcile_diagnoses import MCI, ROOT, adni, match, oasis, stage


class MappingTests(unittest.TestCase):
    def test_etiology_does_not_define_stage(self):
        cases = pd.DataFrame(
            [
                dict(NORMCOG=1, alzdis=1),
                dict(NORMCOG=0, DEMENTED=0, MCIAMEM=1, PROBAD=1),
                dict(NORMCOG=0, DEMENTED=0, IMPNOMCI=1, POSSAD=1),
                dict(NORMCOG=0, DEMENTED=1, alzdis=0),
                dict(NORMCOG=1, DEMENTED=1),
                dict(NORMCOG=0, DEMENTED=2),
                dict(PROBAD=1),
            ]
        ).reindex(columns=["NORMCOG", "DEMENTED", "IMPNOMCI", "PROBAD", "POSSAD", "alzdis"] + MCI)
        self.assertEqual(
            stage(cases).tolist(),
            [
                "CN",
                "MCI",
                "impaired_non_mci",
                "Dementia",
                "conflict",
                "invalid_flag",
                "unclassified",
            ],
        )

    def test_window_tie_and_conflicting_visit(self):
        scans = pd.DataFrame(
            dict(
                subject_id=["a"] * 5,
                scan_day=[10, 20, 385, 386, None],
                processed_path=list("abcde"),
            )
        )
        visits = pd.DataFrame(
            dict(subject_id=["a"] * 2, visit_day=[0, 20], stage=["CN", "conflict"])
        )
        result = match(scans, visits).sort_values("processed_path")
        self.assertEqual(
            result.status.tolist(),
            ["included", "conflict", "conflict", "outside_window", "missing_scan_date"],
        )
        self.assertEqual(result.Group.dropna().tolist(), ["CN"])

    @unittest.skipUnless((ROOT / "train_split.csv").is_file(), "Requires local cohort splits")
    def test_real_cohorts(self):
        a, o = adni(), oasis()
        self.assertEqual(a.groupby("subject_id").split.nunique().max(), 1)
        for rows in [a, o]:
            self.assertTrue(rows.processed_path.is_unique)
            good = rows.dropna(subset=["Group"])
            self.assertTrue(good.gap_days.between(0, 365).all())
            self.assertEqual(set(good.Group), {"CN", "MCI", "Dementia"})
        self.assertTrue(o.loc[o.Group.eq("Dementia"), "DEMENTED"].eq(1).all())
        self.assertTrue(o.loc[o.Group.eq("MCI"), MCI].eq(1).any(axis=1).all())
        self.assertTrue(a.loc[a.Group.notna(), "DX"].eq(a.Group.dropna()).all())
