import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_wrap import inspect, select
from normal_parts.site_wrap_results import apply


class WrapTests(unittest.TestCase):
    def test_fill_versus_replace(self):
        opts = {"rough": 40, "local": 20}
        self.assertEqual(select(opts, 0), "rough")
        self.assertIsNone(select(opts, 15))
        opts["global"] = 20
        self.assertEqual(select(opts, 15), "rough")
        self.assertIsNone(select(opts, 41))
        opts["local"] = 19
        self.assertIsNone(select(opts, 15))

    def test_report_requires_eligible_outline(self):
        rows = {"n": {"k": [20, 0, 0]}}
        data = {"n": {"stability": [0.5, 0.7], "report": None}}
        self.assertEqual(apply(rows, data), rows)
        data["n"]["stability"] = [0.5, 0.95]
        with self.assertRaises(ValueError):
            apply(rows, data)
        data["n"]["report"] = {"images": {"k": [20, {"rough": [15, 30]}]}}
        self.assertEqual(apply(rows, data)["n"]["k"], [20, 15, 30])

    @patch("normal_parts.site_wrap.StableOutline.learn")
    def test_live(self, learn):
        old = np.arange(100) < 40
        masks = {
            k: np.arange(100) < size
            for k, size in (("global", 30), ("local", 30), ("rough", 55))
        }
        learn.return_value.options.return_value = masks
        self.assertIs(next(inspect([], [], [None], [old], 7)), masks["rough"])
        learn.return_value = None
        self.assertIs(next(inspect([], [], [None], [old], 7)), old)
