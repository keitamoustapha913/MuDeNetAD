import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_gap as gap


class GapTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((41, 41), bool)
        self.signals = np.zeros((3, 41, 41), bool)

    def test_scale_peaks_must_coincide(self):
        for j in range(3):
            self.signals[j, 20, j + 15] = True
        out = gap.outlines(self.signals, self.mask, 20)
        self.assertTrue(out["any_scale"].any())
        for name in ("agreement", "fixed", "joint"):
            self.assertFalse(out[name].any())

    def test_spread_and_limit_constrain_growth(self):
        self.signals[:, 20, [10, 30]] = True
        self.mask[19] = False
        for radius, expected in [(5, 5), (18, 10)]:
            out = gap.outlines(self.signals, self.mask, radius)
            self.assertEqual(out["agreement"].sum(), 2)
            result = out["joint"]
            self.assertFalse(result[19].any())
            self.assertTrue(result[20 + expected, 10])
            self.assertFalse(result[21 + expected, 10])

    def test_single_point_stays_local(self):
        self.signals[:, 9, 15] = True
        out = gap.outlines(self.signals, self.mask, 30)
        self.assertEqual(out["joint"].sum(), 1)
        self.assertGreater(out["fixed"].sum(), 1)

    def test_uninformative_reference_is_skipped(self):
        image = np.full((41, 41, 3), 123, "B")
        self.assertIsNone(gap.Reference.fit(self.mask, [image], [image]))
        self.assertIsNone(gap.Gaps.learn([], [image], 7))

    def test_validation_raises_limits_without_setting_radius(self):
        with patch.object(
            gap,
            "fields",
            side_effect=[
                (np.full((3, 2, 2), i), None, w) for i, w in [(1, 10), (2, 20), (4, 40)]
            ],
        ):
            ref = gap.Reference.fit(self.mask, [1, 2], [3])
        self.assertEqual(ref.radius, 15)
        np.testing.assert_array_equal(ref.limits, [4, 4, 4])

    def test_prior_is_preserved_and_no_excess_is_quiet(self):
        ref = gap.Reference(self.mask, np.ones(3), 10)
        model = gap.Gaps([ref])
        for prior in (self.mask, ~self.mask):
            with patch.object(
                gap, "fields", return_value=(np.ones_like(self.signals), self.mask, 10)
            ) as fields:
                out = model.options(None, prior)
                self.assertEqual(fields.call_count, int(not prior.any()))
                for mask in out.values():
                    np.testing.assert_array_equal(mask, prior)
