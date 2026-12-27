import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.shortfall import accept, floor, predict
from normal_parts.shortfall_results import replay


class ShortfallTests(unittest.TestCase):
    def test_normal_lower_bound(self):
        self.assertEqual(floor([180, 120, 190]), 120)
        for cal in ([], [0], [1, np.nan]):
            with self.assertRaises(ValueError):
                floor(cal)

    def test_damage_might_explain_missing_area(self):
        self.assertFalse(accept(-1, 75, 100, 25))
        self.assertTrue(accept(-1, 75, 100, 24))
        self.assertFalse(accept(0, 20, 100, 0))
        self.assertTrue(accept(-1, 75, 100, 25, "total"))

    def test_inference_preserves_local_alarm_unless_shortage_remains(self):
        prior = np.eye(4, dtype=bool)
        mask = ~prior
        with patch("normal_parts.shortfall.measure") as measure:
            space = unittest.mock.Mock()
            space.extract.return_value = (mask, None)
            measure.return_value = ({"total": 6}, None)
            self.assertIs(predict(None, space, None, prior, -0.1, 10), prior)
            self.assertIs(predict(None, space, None, prior, -0.1, 11), mask)

    def test_replay_checks_segmentation_and_coverage(self):
        rows = {"a": {"photo": [15, 0, 1]}}
        extent = {"a": {"images": {"photo": [15, [-0.5]]}}}
        agreement = {"a": {"images": {"photo": [15, {"total": 5}]}}}
        data = {"a": {"cal": [8, 9], "images": {"photo": [15, 5, 12, 17]}}}
        self.assertEqual(
            replay(rows, data, extent, agreement)["a"]["photo"], [15, 12, 17]
        )
        agreement["a"]["images"]["photo"][1]["total"] = 6
        with self.assertRaises(ValueError):
            replay(rows, data, extent, agreement)
        data["a"]["images"].clear()
        with self.assertRaises(ValueError):
            replay(rows, data, extent, agreement)
