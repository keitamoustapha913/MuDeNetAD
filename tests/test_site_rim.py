import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_rim import inspect, select
from normal_parts.site_rim_results import apply


class RimTests(unittest.TestCase):
    def test_require_gap_and_matching_survivor(self):
        opts = {"arc": True}
        for stats in ([1, 0, 1, 0.4], [1, 1, -1, 0.4], [0, 2, 1, 0.4], [1, 2, 1, 0.8]):
            self.assertIsNone(select(stats, opts, 100, 0))
        self.assertEqual(select([1, 1, 1, 0.4], opts, 100, 0), "arc")
        self.assertIsNone(select([1, 1, 1, 0.2], opts, 100, 300))
        self.assertEqual(
            select([1, 1, 1, 0.2], {"extra": True, "arc": True}, 100, 300), "extra"
        )

    def test_audit_and_coverage(self):
        rows = {"n": {"k": [20, 0, 0]}}
        damage = {
            "n": {"area": 100, "images": {"k": [20, [1, 0, 1, 0.4], {"arc": [10, 12]}]}}
        }
        shapes = {"n": {"images": {"k": [[20, 15, 19], ["bend"]]}}}
        self.assertEqual(apply(rows, {"n"}, damage, shapes)["n"]["k"], [20, 15, 19])
        rows["n"]["k"] = [20, 2, 4]
        self.assertEqual(apply(rows, {"n"}, damage, shapes), rows)
        damage["n"]["images"]["k"][1][1] = 3
        self.assertEqual(apply(rows, {"n"}, damage, shapes)["n"]["k"], [20, 10, 12])
        shapes["n"]["images"].clear()
        with self.assertRaises(ValueError):
            apply(rows, {"n"}, damage, shapes)

    @patch("normal_parts.site_rim.discover_route", return_value=("mobile", None, None))
    @patch("normal_parts.site_rim.MotifDamage.learn")
    @patch("normal_parts.site_rim.ShapeAlarm.learn")
    def test_live_priority(self, shape, damage, route):
        image = np.zeros((10, 10, 3), np.uint8)
        blank = np.zeros((10, 10), bool)
        arc = ~blank
        fallback = arc.copy()
        model = damage.return_value
        model.area = 100
        model.observe.return_value = ()
        model.options.side_effect = [
            ([1, 1, 1, 0.3], {"arc": arc}),
            ([1, 0, 1, 0.3], {}),
            ([1, 0, 1, 0.3], {}),
        ]
        shape.return_value.predict.return_value = fallback
        a, b, c = inspect([], [], [image] * 3, [blank, blank, arc], 7)
        self.assertIs(a, arc)
        self.assertIs(b, fallback)
        self.assertIs(c, arc)
        shape.return_value.predict.assert_called_once()
