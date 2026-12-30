import unittest

import numpy as np

from normal_parts.mobile_expand import examples, has_hole, proposals
from normal_parts.mobile_expand_results import extend


class Completion(unittest.TestCase):
    def test_only_connected_unassigned_pixels(self):
        core = np.zeros((100, 100), bool)
        core[30:50, 30:50] = True
        p = np.zeros_like(core, float)
        p[30:50, 48:90] = 0.7
        p[50:54, 30:42] = 0.4
        p[90:, 90:] = 1
        _, tight, wide = proposals(p, core, p, [(38, 20, 1)], [], [])
        self.assertTrue(tight[40, 50])
        self.assertFalse(tight[40, 55])
        self.assertFalse(tight[52, 35])
        self.assertTrue(wide[52, 35])
        self.assertFalse(wide[95, 95])
        self.assertTrue(wide[tight].all())

    def test_holes_are_enclosed(self):
        m = np.ones((32, 32), bool)
        m[10:22, 10:22] = False
        self.assertTrue(has_hole(m))
        m[:12, 14] = False
        self.assertFalse(has_hole(m))

    def test_corruption_stays_inside_target(self):
        data = examples(
            [np.zeros((128, 128), "B")], {0: []}, {0: [(32, 32, 1)] * 10}, 42
        )
        self.assertTrue((data[:, 2] <= data[:, 3]).all())
        self.assertTrue((data[:, 2] < data[:, 3]).any())

    def test_keep_hole_and_reject_non_nested_predictions(self):
        base = {"p": (100, [[45, 70]])}
        support = {"level": 110, "images": {"p": [1, 1, 100, [[40, 60], [55, 90]]]}}
        record = {
            "examples": 10,
            "images": {"p": [80, True, [[55, 90], [52, 80], [57, 96]]]},
        }
        self.assertEqual(extend(base, record, support)["p"][1][-1], [45, 70])
        record["images"]["p"][2][-1] = [51, 96]
        with self.assertRaises(ValueError):
            extend(base, record, support)

    def test_dim_rule_uses_normal_level_and_prior_area(self):
        support = {"level": 110, "images": {"p": [1, 1, 100, [[40, 60], [55, 90]]]}}
        for brightness, area, expected in (
            (109, 70, [52, 80]),
            (110, 70, [45, 70]),
            (90, 120, [45, 120]),
        ):
            base = {"p": (100, [[45, area]])}
            record = {
                "examples": 10,
                "images": {"p": [brightness, False, [[55, 90], [52, 80], [57, 96]]]},
            }
            self.assertEqual(extend(base, record, support)["p"][1][-1], expected)
