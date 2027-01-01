import unittest
from unittest.mock import patch

import numpy as np

from texture_candidates import candidates, fit


class TextureTest(unittest.TestCase):
    def test_isolated_brightness_change_without_chroma(self):
        normal = np.full((64, 64, 3), 80, "B")
        with patch("texture_candidates.read", return_value=normal):
            stats = fit(["a", "b"])
        image = normal.copy()
        image[32, 32] = 255
        peaks = dict(candidates(image, stats))
        self.assertEqual(len(peaks), 8)
        for key, points in peaks.items():
            self.assertLessEqual(len(points), 8)
            self.assertTrue(all(np.isfinite(v) for _, _, v in points))
            if key.endswith("chroma"):
                self.assertEqual(points[0][-1], 0)
            else:
                self.assertEqual(points[0][:2], (32, 32))
                self.assertGreater(points[0][-1], 0)

    def test_statistics_reflect_training_variation(self):
        image = np.zeros((32, 32, 3), "B")
        with patch("texture_candidates.read", side_effect=[image, image + 255]):
            mean, std = fit(["a", "b"])["color"]
        np.testing.assert_allclose(mean[..., 0], 0.5)
        np.testing.assert_allclose(std[..., 0], 0.5)
        with self.assertRaises(ValueError):
            fit([])


class CoverageTest(unittest.TestCase):
    def test_require_the_union_of_both_runs_and_count_hits_once(self):
        from texture_candidates_report import summarize

        lines = [f"p{i % 5} good/{i} 0 0 0 0 0" for i in range(1567)]
        first = lines + ["p1 structural_anomalies/001 50 0 0 0 0"]
        second = lines + ["p1 structural_anomalies/001 50 0 0 5 10"]
        rows = [(f"p{i}", {"field": 3}, {"field": 1}, {}) for i in range(5)]
        with self.assertRaises(ValueError):
            summarize(rows, [first, second])
        rows[1][3]["structural_anomalies/001"] = {"field": [2, 3, False]}
        totals, coverage = summarize(rows, [first, second])
        self.assertEqual(totals["field"], [0, 1, 0, 5])
        self.assertEqual(len(coverage), 1)
        rows[1][3]["structural_anomalies/001"]["field"] = [2, 3, True]
        with self.assertRaises(ValueError):
            summarize(rows, [first, second])
