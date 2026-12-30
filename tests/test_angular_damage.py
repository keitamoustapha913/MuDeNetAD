import unittest

import numpy as np

from normal_parts.angular_damage import locate, polar, segment
from normal_parts.angular_damage_results import extend


class AngularDamage(unittest.TestCase):
    def test_polar_wrap(self):
        image = np.zeros((29, 29), np.uint8)
        image[14, 24] = 128
        x = polar(image)
        self.assertEqual(x.shape, (1, 14, 32))
        self.assertEqual(x[0, 10, 0], 0)
        self.assertEqual(x[0, 10, 16], -1)
        z = np.full(32, -1.0)
        z[[31, 0, 1]] = 1
        mask = segment(image.shape, (14, 14), z, [7, 11])
        self.assertTrue(mask[14, 24])
        self.assertFalse(mask[14, 4])
        self.assertFalse(mask[14, 14])

    def test_incomplete_candidates(self):
        a = np.ones((29, 29), np.float32)
        peaks = locate(a, (a, a), 4)
        self.assertEqual(peaks.shape, (4, 3))
        self.assertTrue((peaks[1:, 2] < 0).all())

    def test_whole_rim_when_majority_damaged(self):
        z = np.ones(32)
        z[0] = -1
        m = segment((31, 31), (15, 15), z, [7, 11])
        self.assertTrue(m[15, 25])
        self.assertFalse(m[15, 27])

    def test_controls(self):
        r = {
            "agreement": 0.7,
            "limit": 0.66,
            "radii": [7, 11],
            "threshold": 3,
            "images": {"k": [4, 1000, 90, 60, 70]},
        }
        for area, expected in [
            (300, [300, 70, 300, 70]),
            (0, [0, 0, 70, 70]),
            (50, [50] * 4),
        ]:
            _, options = extend({"k": (90, [[0, area]])}, r)["k"]
            self.assertEqual([opt[1] for opt in options], expected)
        for field, value in [(0, 3), (0, float("nan")), (2, 91), (3, 71), (4, 1001)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = r["images"]["k"].copy()
                bad[field] = value
                extend({"k": (90, [[0, 0]])}, {**r, "images": {"k": bad}})
