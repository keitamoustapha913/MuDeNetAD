import unittest

import numpy as np

from normal_parts.axis_review import decision
from normal_parts.axis_witness_results import replay
from normal_parts.fragment_location import distance


class ReviewTests(unittest.TestCase):
    def test_require_two_short_measurements_and_smaller_alternative(self):
        for sizes, area, expected in (
            ([42, 46], 60, "adjusted"),
            ([42, 46], 90, "keep"),
            ([42, 46], 0, "keep"),
            ([29, 45], 10, "keep"),
            ([40, 90], 50, "fragment"),
        ):
            self.assertEqual(decision(sizes, [44, 68], 5, 80, area), expected)

    def test_reject_unsupported_replacements(self):
        old = {"case": [60, 3, 80]}
        row = {
            "ranked": old["case"],
            "fixed": old["case"],
            "adjusted": [60, 0, 0],
            "features": np.ones((2, 5)).tolist(),
            "sizes": [91, 70],
            "shared": 80,
        }
        evidence = {"changes": {"case": row}, "expected": [40, 70], "tolerance": 6}
        fragments = {"case": [60, {}]}
        self.assertEqual(replay(old, evidence, fragments)["review"], old)
        fragments["case"][1]["train_peak_1"] = [30, 40]
        self.assertEqual(
            replay(old, evidence, fragments)["review"]["case"], [60, 30, 40]
        )
        row["shared"] = 10
        self.assertEqual(replay(old, evidence, fragments)["review"], old)
        row["shared"] = 81
        with self.assertRaises(ValueError):
            replay(old, evidence, fragments)

    def test_distance_uses_nearest_component(self):
        mask = np.zeros((30, 80), bool)
        mask[6, 50] = True
        self.assertEqual(distance(mask, np.array([[3, 5], [50, 10]])), 4)
