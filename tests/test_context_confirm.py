import unittest
from unittest.mock import Mock

import numpy as np

from context_confirm import Confirm, accept
from context_confirm_report import apply, data
from context_rescue_report import combined_tables


class ConfirmationTest(unittest.TestCase):
    def test_strict_limits(self):
        self.assertTrue(accept(1.1, [1.1, 1.1]))
        self.assertFalse(accept(1, [2, 2]))
        self.assertFalse(accept(2, [1, 2]))
        self.assertFalse(accept(2, [2, 1]))
        self.assertFalse(accept(2, []))

    def test_union_without_unconfirmed_regions(self):
        obj = Confirm.__new__(Confirm)
        masks = np.eye(4, dtype=bool).reshape(4, 2, 2)
        obj.candidates = Mock(
            return_value=[
                ([0, 0, 2], [2, 2], masks[0]),
                ([0, 0, 2], [2, 1], masks[1]),
                ([0, 0, 1], [2, 2], masks[2]),
                ([0, 0, 2], [2, 2], masks[3]),
            ]
        )
        image = np.zeros((2, 2, 3))
        prior = masks[1]
        self.assertIs(obj.predict(image, prior), prior)
        obj.candidates.assert_not_called()
        result = obj.predict(image, np.zeros((2, 2), bool))
        np.testing.assert_array_equal(result, masks[0] | masks[3])

    def test_primary(self):
        prior = combined_tables()
        archive = data()
        stats, changed = apply(prior, archive, 0, "joint")
        self.assertEqual(changed, [("splicing_connectors", "structural_anomalies/019")])
        self.assertEqual(stats["passed"], 15)
        s = stats["all"]["structural_anomalies"]
        self.assertEqual((s["overlap"], s["healthy_alarms"]), (419, 0))
        self.assertEqual(
            (s["correct_pixels"], s["predicted_pixels"]),
            (2133423 + 816, 2427056 + 1968),
        )

    def test_seed_controls(self):
        archive = data()
        prior = combined_tables()
        for i, expected in enumerate([(419, 0, 15), (418, 0, 15), (418, 1, 14)]):
            stats, _ = apply(prior, archive, i, "joint")
            s = stats["all"]["structural_anomalies"]
            self.assertEqual(
                (s["overlap"], s["healthy_alarms"], stats["passed"]), expected
            )
        a, b, c = archive["splicing_connectors"]
        key = "structural_anomalies/019"
        self.assertEqual(a[key][0][2], b[key][0][2])
        self.assertLess(max(b[key][0][1]), 1)
        self.assertNotIn(key, c)
