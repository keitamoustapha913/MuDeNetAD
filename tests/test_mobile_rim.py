import unittest

import numpy as np

from normal_parts.mobile_rim import measures, outer_features, sector, supported
from normal_parts.mobile_rim_results import extend


class TestRim(unittest.TestCase):
    def test_center_is_hidden(self):
        x = np.zeros((1, 2, 27, 96), "f")
        x[:, :, 13:22] = 180
        y = x.copy()
        y[:, :, 4:10, ::2] = 220
        np.testing.assert_array_equal(outer_features(x), outer_features(y))
        self.assertGreater(measures(y)[0, 0, 0], measures(x)[0, 0, 0])

    def test_spare_can_only_supply_center(self):
        values = np.ones((1, 4, 3))
        scores = np.array([[2, -2, 3, -2]])
        actual = supported(values, scores, 2)
        np.testing.assert_array_equal(
            actual[0], [[1, 1, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0]]
        )

    def test_arc_wrap_and_radius(self):
        angles = np.zeros(96, bool)
        angles[[-1, 0, 1]] = True
        mask = sector((60, 60), np.array([30, 30]), [12, 24], angles)
        self.assertTrue(mask[29:32, 50].all())
        self.assertFalse(mask[30, 10])
        self.assertTrue(mask[30, 54])
        self.assertFalse(mask[30, 55])
        self.assertFalse(mask[30, 41])

    def test_gap_rotation(self):
        x = np.full((1, 1, 27, 96), 50, "f")
        x[:, :, 13:22] = 200
        x[:, :, :, 1:4] = 50
        ref = measures(x)
        self.assertGreater(ref[0, 0, 2], 0)
        np.testing.assert_allclose(measures(np.roll(x, 47, -1)), ref)

    def test_preserve_when_no_network_votes(self):
        base = {"x": (4, [[2, 5]])}
        record = {"limits": [1, 1, 1], "images": {"x": [1, 1.3, 4, [[2, 4], [0, 0]]]}}
        self.assertEqual(extend(base, record)["x"][1][-1], [2, 5])

    def test_reject_inconsistent_center(self):
        base = {"x": (4, [[2, 5]])}
        record = {"limits": [1, 1, 1], "images": {"x": [0, 1.3, 4, [[2, 4], [3, 3]]]}}
        with self.assertRaises(ValueError):
            extend(base, record)
