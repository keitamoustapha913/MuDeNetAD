import unittest

import numpy as np

from normal_parts.outline_repair import choose, envelope, fit, follow, options
from normal_parts.outline_repair_check import validation
from normal_parts.outline_repair_results import compare


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((160, 220), bool)
        self.prior[30:130, 30:190] = True
        self.local = np.zeros_like(self.prior)
        self.local[30:68, 90:125] = True
        self.obs = self.prior & ~self.local

    def test_interpolate_intact_flanks_in_all_directions(self):
        for turn in range(4):
            args = [np.rot90(a, turn) for a in (self.obs, self.prior, self.local)]
            region, touched = envelope(*args, {})
            self.assertTrue(touched)
            restored = np.rot90(region, -turn)
            self.assertTrue(restored[30, 100])
            self.assertFalse(restored[29, 100])

    def test_interior_does_not_invent_an_edge(self):
        hole = np.zeros_like(self.prior)
        hole[72:83, 105:113] = True
        region, touched = envelope(self.prior & ~hole, self.prior, hole, {})
        self.assertFalse(touched)
        self.assertTrue(region.all())

    def test_follow_only_connected_material(self):
        active = self.local.copy()
        active[83:86, 95:99] = True
        np.testing.assert_array_equal(follow(self.local, active), self.local)
        _, opts = options(
            self.obs, self.prior, self.local, np.zeros_like(active, "f"), {}
        )
        self.assertFalse(opts["linear3"][29, 100])
        self.assertTrue(opts["linear3"][30, 100])

    def test_area_confirmation(self):
        sizes = {"linear3": 900}
        for size in (0, 599, 1351):
            self.assertIsNone(choose(sizes, True, size))
        self.assertEqual(choose(sizes, True, 900), "linear3")
        self.assertEqual(choose(sizes, True, 599, "unguarded"), "linear3")
        self.assertIsNone(choose({}, True, 900))

    def test_learn_and_validate_flat_contour(self):
        from unittest.mock import Mock

        # Extend the strip to both borders so median filtering cannot round corners.
        self.prior[30:130, :] = True
        im = np.repeat(np.uint8(self.prior[:, :, None]) * 150, 3, axis=2)
        weights = fit([im] * 6, self.prior, 50, 42)
        self.assertIn("both", weights)
        m = Mock()
        m.outline.prior = self.prior.astype("f")
        m.outline.threshold = 50
        count, errors = validation(m, np.stack([im] * 2), weights)
        self.assertGreater(count, 0)
        np.testing.assert_allclose(errors, [0.0, 0.0])

    def test_replay_rejects_missing_candidates(self):
        with self.assertRaises(ValueError):
            compare(
                {"n": {"k": [10, 5, 10]}},
                {"n": {"images": {"k": [10, True, {"fixed": [5, 8]}]}}},
            )
