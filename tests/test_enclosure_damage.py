import unittest

import numpy as np

from normal_parts.enclosure_damage import depth, eligible, observe, propose
from normal_parts.enclosure_damage_results import extend


class EnclosureDamage(unittest.TestCase):
    def setUp(self):
        self.im = np.full((120, 160), 12, np.uint8)
        self.im[15:105, 20:140] = 75

    def test_select_stable_frame_only(self):
        self.assertTrue(eligible([self.im] * 3))
        self.assertFalse(eligible([self.im, np.zeros_like(self.im)]))
        self.assertIsNone(observe(np.zeros_like(self.im), 15))

    def test_rotation(self):
        frame = (np.array([100, 10]), np.array([[0, 1], [-1, 0]]), np.array([80, 70]))
        d = depth(self.im, frame)
        self.assertEqual(d[40, 50], 20)
        self.assertEqual(d[40, 110], -10)

    def test_classifier_and_depth_independent(self):
        self.im[55:65, 65:75] = 12
        sample = observe(self.im, 15)
        _, (raw, learned) = propose(sample, 5, 8, lambda x: np.ones(len(x)), [100, 0])
        self.assertFalse(raw.any())
        self.assertTrue(learned[60, 70])
        self.assertFalse(learned[:15].any())
        self.assertIsNone(propose(sample, 5, 8, lambda x: np.ones(len(x)), [100, 1]))

    def test_replay(self):
        item = [[2.0, 6.0], 40, [[0, 0], [30, 50]]]
        rec = {
            "limits": [2.0, 5.0],
            "cut": 15,
            "margin": 5,
            "high": 8,
            "images": {"k": item},
        }
        for area, expected in [(0, 50), (10, 50), (20, 20)]:
            _, out = extend({"k": (40, [[0, area]])}, rec)["k"]
            self.assertEqual(out[-1][1], expected)
            self.assertEqual(out[1][1], area)
        for scores in [[3, 6], [1, 4], [1, float("nan")]]:
            with self.assertRaises(ValueError):
                extend(
                    {"k": (40, [[0, 0]])}, {**rec, "images": {"k": [scores, *item[1:]]}}
                )
