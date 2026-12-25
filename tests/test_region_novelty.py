import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.region_novelty import RegionNovelty, compare, features, peak_mask
from normal_parts.region_novelty_results import METHODS, audit, verify


class TestRegionNovelty(unittest.TestCase):
    def test_feature_grid(self):
        im = np.full((64, 80, 3), 200, np.uint8)
        f = features(im)
        self.assertEqual(f.shape, (8, 10, 30))
        self.assertTrue(np.isfinite(f).all())

    def test_peak_keeps_one_connected_region(self):
        z = np.zeros((20, 20, 3), "f")
        z[5:7, 5:7] = 1
        self.assertFalse(peak_mask(z, (160, 160)).any())
        z[5:7, 5:7] = 2
        z[12:15, 10:12] = 1.5
        out = peak_mask(z, (160, 160))
        self.assertTrue(out[44, 44])
        self.assertFalse(out[107, 88])

    def test_replacement_only_when_separate_and_local(self):
        a = np.eye(10, dtype=bool)
        b = np.roll(a, 3, axis=1)
        self.assertIs(compare(a, b, b, 100)["resolved"], b)
        self.assertIs(compare(a, b, b, 50)["resolved"], a)
        self.assertIs(compare(a, b, a | b, 500)["resolved"], a)
        self.assertIs(compare(a, b, b, 100)["local"], a)
        self.assertIs(compare(a & False, b, a, 100)["local"], a)

    def test_pass_through(self):
        prior = Mock()
        prior.predict.return_value = np.eye(6, dtype=bool)
        self.assertIs(
            RegionNovelty(prior, None).predict(None), prior.predict.return_value
        )

    def test_reject_overlapping_replacement(self):
        row = {key: [8, 5, 7] for key in METHODS}
        row["resolved"] = [8, 4, 5]
        with self.assertRaisesRegex(ValueError, "replacement"):
            audit(
                {"images": {"a": row}, "limits": [[1, 1, 1]]},
                {"images": {"a": {"joined": row["prior"]}}},
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_region_novelty_results.json").read_text()
        )
        reports = verify(runs, root)["breakfast_box"]
        self.assertEqual(set(reports), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["breakfast_box"][seed]["images"]), 275)
            for metric in ("logical_anomalies", "combined", "structural_anomalies"):
                self.assertTrue(report["resolved"][metric]["passed"])
            for metric in ("mean", "dice"):
                self.assertGreater(
                    report["local"]["structural_anomalies"][metric],
                    report["global"]["structural_anomalies"][metric],
                )
