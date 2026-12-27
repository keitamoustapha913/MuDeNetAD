import json
import lzma
import unittest

import numpy as np

from normal_parts.extent_sets import confidence, modes, repair
from normal_parts.five_product_audit import COUNTS, SPLITS


class ExtentTest(unittest.TestCase):
    def test_mobile_modes_exclude_static_marking(self):
        rows = [
            np.array(
                [
                    [100, 12, 100, 100, t, 100],
                    [150, 15, 200, 200, t, 100],
                    [250, 13, 100, 200, 0, 100],
                ]
            )
            for t in np.linspace(0, np.pi, 24, endpoint=False)
        ]
        sizes = modes(rows)
        np.testing.assert_allclose(sizes, [100, 150], atol=5)

    def test_normal_alternative_needs_distinct_origins(self):
        expected = np.array([100, 150])
        scores = np.array([7.0, 6.0, 6.0])
        lengths = np.array([[100.0], [100.0], [150.0]])
        points = np.array([[0, 0], [0, 60], [0, 60]])
        records = [(7,), (6,)]
        self.assertEqual(
            confidence((records, (scores, lengths, points)), expected, 10), 0
        )
        points[2] = points[0]
        self.assertEqual(
            confidence((records, (scores, lengths, points)), expected, 10), 1
        )

    def test_interval_for_shorter_than_expected(self):
        rows = [
            (9, 100, np.array([5, 20]), np.array([1, 0])),
            (8, 120, np.array([5, 60]), np.array([1, 0])),
        ]
        area = repair((90, 180), rows, np.array([100, 150]), 10)
        self.assertTrue(area[60, 140])
        self.assertFalse(area[60, 100])
        self.assertFalse(area[20].any())

    def test_archive_coverage_and_no_overrides(self):
        with lzma.open("normal_parts_extent_sets.xz") as f:
            report = json.load(f)
        with lzma.open("normal_parts_peak_set_full.xz") as f:
            baseline = json.load(f)
        self.assertEqual(report.keys(), COUNTS.keys())
        for name, run in report.items():
            if len(run["sizes"]) != 2:
                self.assertEqual(set(run), {"sizes"})
                continue
            for seed in ("42", "7"):
                control = baseline[name][1]
                for rows in run[seed]["rows"].values():
                    self.assertEqual(rows.keys(), control.keys())
                    for split, count in zip(SPLITS, COUNTS[name], strict=True):
                        self.assertEqual(
                            sum(k.startswith(split + "/") for k in rows), count
                        )
                    for key, v in rows.items():
                        base = control[key][1]["presence" + seed]
                        self.assertEqual(v[0], base[0])
                        if base[2]:
                            self.assertEqual(v, base)
