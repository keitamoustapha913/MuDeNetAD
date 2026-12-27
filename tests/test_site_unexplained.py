import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_unexplained import inspect, select
from normal_parts.site_unexplained_results import apply


class UnexplainedTest(unittest.TestCase):
    def test_require_dense_support(self):
        self.assertIsNone(select({"net": 200, "closed": 99}, 0))
        self.assertEqual(select({"net": 200, "closed": 100}, 0), "net")
        self.assertEqual(select({"net": 200, "closed": 110}, 40), "closed")
        self.assertIsNone(select({"net": 200, "closed": 110}, 110))
        self.assertEqual(select({"net": 200, "closed": 160}, 100), "net")
        self.assertIsNone(select({}, 0))

    def test_records(self):
        r = {"x": {"k": [300, 20, 25]}}
        a = {"x": {"images": {"k": [300, {"net": [50, 100], "closed": [10, 60]}]}}}
        self.assertEqual(apply(r, a, {"x"})["x"]["k"], [300, 10, 60])
        self.assertEqual(r["x"]["k"], [300, 20, 25])
        with self.assertRaises(ValueError):
            apply(r, a, set())
        a["x"]["images"]["k"][0] = 400
        with self.assertRaises(ValueError):
            apply(r, a, {"x"})

    @patch("normal_parts.site_unexplained.MobileResidue.learn")
    @patch("normal_parts.site_unexplained.discover_route")
    def test_live(self, route, learn):
        old = np.arange(100) < 30
        compact = np.arange(100) < 55
        route.return_value = ("spatial", None, None)
        self.assertIs(next(inspect([], [], [None], [old], 7)), old)
        learn.assert_not_called()
        route.return_value = ("mobile", None, None)
        learn.return_value.options.return_value = {
            "net": np.ones(100, bool),
            "closed": compact,
        }
        self.assertIs(next(inspect([], [], [None], [old], 7)), compact)
