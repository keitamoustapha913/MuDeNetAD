import unittest

from normal_parts.site_tint import select
from normal_parts.site_tint_results import apply

LIMITS = {"color": 2, "gap": 10, "42": 25, "7": 53}


class TintTest(unittest.TestCase):
    def test_require_both_for_existing_warning(self):
        opts = {"color": 90, "42": 65}
        self.assertEqual(select(LIMITS, opts, 700, "42", True), ("color", 0))
        self.assertIsNone(select(LIMITS, opts, 700, "7", True))
        self.assertIsNone(select(LIMITS, opts, 700, "42", False))
        self.assertIsNone(select(LIMITS, {"color": 90, "42": 25}, 700, "42", True))
        self.assertEqual(select(LIMITS, opts, 0, "7", False), ("color", 0))

    def test_gap_only_fills_a_blank(self):
        self.assertEqual(select(LIMITS, {"gap": 80}, 0, "7", False), ("gap", 2))
        self.assertIsNone(select(LIMITS, {"gap": 80}, 1, "7", True))

    def test_replay_validates_records(self):
        old = {"x": {"a": [50, 2, 100]}}
        routes = {"x": [{"separation": 1.4, "validation": 1, "stable": 0.5}]}
        opts = {"color": [[30, 45]], "42": [[25, 35]]}
        data = {"x": [LIMITS, {"a": [50, opts]}]}
        self.assertEqual(apply(old, data, routes, "42")["x"]["a"], [50, 30, 45])
        self.assertEqual(apply(old, data, routes, "7"), old)
        with self.assertRaises(ValueError):
            apply(old, data, {}, "42")
        data["x"][1]["a"][0] = 55
        with self.assertRaises(ValueError):
            apply(old, data, routes, "42")
