from unittest import TestCase, skipUnless

import joblib
import numpy as np
import pandas as pd

from mxai.data.align_clinical import FEATURES, OUT, PRIMARY, TESTS, nearest
from mxai.data.foundation_data import FoundationDataset


class Checks(TestCase):
    def test_clinical_matching(self):
        scans = pd.DataFrame(
            dict(
                subject_id=["a", "b", "c", "d"],
                processed_path=list("abcd"),
                cohort="example",
                scan_day=[10, 100, 20, 10],
            )
        )
        v = pd.DataFrame(
            dict(
                subject_id=list("aaabbcd"),
                day=[5, 10, 15, 100, 100, 201, 376],
                MMSE=[20, 60, 21, 13, 14, 22, 9],
            )
        )
        nearest(scans, v, "MMSE", [])
        self.assertEqual(scans.MMSE.iloc[0], 20)
        self.assertTrue(scans.MMSE.iloc[1:].isna().all())
        self.assertEqual(scans.MMSE_365.iloc[2], 22)
        self.assertTrue(pd.isna(scans.MMSE_365.iloc[3]))

    @skipUnless((OUT / "audit.csv").is_file(), "Requires local foundation data")
    def test_selection(self):
        d = pd.read_csv(OUT / "audit.csv")
        selected = d[d.decision.eq("selected")]
        self.assertTrue(selected.gap_days.le(PRIMARY).all())
        self.assertTrue(selected.qc.eq("pass").all())
        self.assertTrue(selected.subject_id.notna().all())
        for c in ("voxel_hash", "file_hash", "processed_path", "session"):
            self.assertTrue(selected[c].is_unique)
        for t in TESTS:
            self.assertTrue(
                selected.loc[selected[t].notna(), t + "_offset"].abs().le(PRIMARY).all()
            )
        for part in ("train", "val", "test"):
            original = pd.read_csv(OUT.parents[1] / f"{part}_split.csv", usecols=["PTID"])
            self.assertTrue(selected[selected.split.eq(part)].subject_id.isin(original.PTID).all())
        self.assertTrue(selected.groupby("subject_id").split.nunique().eq(1).all())
        self.assertEqual(len(selected), len(pd.read_csv(OUT / "manifest.csv")))

    @skipUnless((OUT / "manifest.csv").is_file(), "Requires local foundation data")
    def test_folds_and_fitting(self):
        m = pd.read_csv(OUT / "manifest.csv").set_index("session")
        dev = set(m.index[m.split.isin(["train", "val"])])
        seen = set()
        for i in [None, *range(5)]:
            f = OUT / ("holdout" if i is None else f"fold_{i}")
            p = joblib.load(f / "clinical.joblib")
            tr = pd.read_csv(f / "train.csv")
            va = pd.read_csv(f / "val.csv")
            self.assertFalse(set(tr.subject_id) & set(va.subject_id))
            self.assertEqual(set(tr.session) | set(va.session), dev)
            if i is not None:
                self.assertFalse(seen & set(va.session))
                seen.update(va.session)
            np.testing.assert_allclose(p[0].statistics_, m.loc[tr.session, FEATURES].median())
            for key in ["train", "val"] if i is not None else ["train", "val", "test", "external"]:
                d = pd.read_csv(f / f"{key}.csv")
                self.assertTrue(np.isfinite(d[FEATURES]).all().all())
                np.testing.assert_allclose(
                    d[FEATURES], p.transform(m.loc[d.session, FEATURES]), atol=1e-5
                )
                self.assertEqual(d.target.nunique(), 3)
            weights = pd.read_csv(f / "train_weights.csv")
            self.assertEqual(weights.session.tolist(), tr.session.tolist())
            self.assertLess(weights.balanced_weight.groupby(tr.Group).sum().std(), 1e-6)
        self.assertEqual(seen, dev)

    @skipUnless((OUT / "schema.json").is_file(), "Requires local foundation data")
    def test_loading(self):
        for part in ["train", "val", "test", "external"]:
            d = FoundationDataset(part)
            image, tab, y = d[0]
            self.assertEqual(tuple(image.shape), (1, 128, 128, 128))
            self.assertEqual(len(tab), 7)
            self.assertEqual(y.item(), d.df.target.iloc[0])
        binary = FoundationDataset(
            "val", fold=1, modality="tabular", classes=["MCI", "Dementia"], panel="without_mmse"
        )
        self.assertEqual(set(binary.y.tolist()), {0, 1})
        self.assertEqual(binary[0][0].shape[0], 6)
