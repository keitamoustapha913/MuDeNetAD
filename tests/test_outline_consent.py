import unittest

import numpy as np

from normal_parts.outline_consent import agreements
from normal_parts.outline_consent_results import replay


class ConsentTests(unittest.TestCase):
    def test_require_shared_area_over_union(self):
        field = np.zeros((10, 10))
        field[:4] = 1
        prior = np.zeros_like(field, bool)
        prior[:3] = True
        prior[7] = True
        matches = list(agreements(field, prior, {"zero": 0, "tail": 1}))
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][:3], ("zero", 30, 50))
        np.testing.assert_array_equal(matches[0][-1], field > 0)
        self.assertFalse(list(agreements(field, ~prior, {"zero": 0})))

    def test_exclude_excessive_growth(self):
        old = {"x": [45, 25, 40]}
        data = {
            "levels": {"zero": 0, "rare": 1, "tail": 2},
            "changes": {"x": {"zero": [[30, 50, [45, 31, 50]]]}},
        }
        outputs = replay(old, data)
        self.assertEqual(outputs["zero_half"]["x"], [45, 31, 50])
        self.assertEqual(outputs["zero_two_thirds"], old)
        data["changes"]["x"]["zero"][0][2][1] = 36
        with self.assertRaises(ValueError):
            replay(old, data)
