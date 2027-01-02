import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_dense_extent import calibrate, compare, highlight


class ExtentTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            distance=np.arange(0, 91, 2), sizes=np.array([57, 83]), radius=14
        )
        self.rows = np.array(
            [
                [4.0, 4.0, 5.0, 20.0, 30.0, 0.0, 14.0],
                [3.0, 5.0, -4.0, 20.0, 65.0, 0.0, 14.0],
            ]
        )

    def test_selects_first_margin_without_healthy_warnings(self):
        d = self.model.distance
        healthy = np.stack([(d < 50).astype(float), (d < 76).astype(float)])
        self.assertEqual(calibrate([healthy], self.model), 0.0)
        ambiguous = healthy.copy()
        ambiguous[0, d >= 50] = 0.62
        self.assertAlmostEqual(calibrate([healthy, ambiguous], self.model), 0.15)

    def test_duplicate_lengths_mark_both_tips(self):
        m = highlight(
            (200, 200), self.rows, [0, 0], np.array([57, 57]), self.model.sizes, 14
        )
        self.assertTrue(m[60, 160] and m[130, 160])
        self.assertFalse(m[60, 40])

    def test_early_tip_only_paints_the_shortened_member(self):
        m = highlight(
            (200, 200), self.rows, [0, 0], np.array([37, 83]), self.model.sizes, 14
        )
        self.assertTrue(m[60, 120])
        self.assertFalse(m[130].any())
        self.assertFalse(m[60, 160])

    def test_existing_warning_is_preserved(self):
        d = self.model.distance
        self.model.examples = 2
        self.model.predict = lambda im, pts: (
            [0, 0],
            np.stack([(d < 50).astype(float)] * 2),
        )
        prior = np.eye(200, dtype=bool)
        with patch("normal_parts.shared_dense_extent.learn", return_value=self.model):
            rows = list(
                compare(
                    [0, 1],
                    None,
                    None,
                    1,
                    self.model,
                    7,
                    np.stack([self.rows] * 2),
                    1,
                    [prior],
                )
            )
        self.assertEqual(len(rows), 2)
        for _, maps in rows:
            self.assertIs(maps[0], prior)
