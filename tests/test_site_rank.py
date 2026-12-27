import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.site_rank import RankedInventory
from normal_parts.site_rank_results import apply


class RankTests(unittest.TestCase):
    def setUp(self):
        self.prior = {"a": [10, 2, 4]}
        self.scores = {"raw": 1, "verified": 4}
        self.options = {"disjoint": [8, 9], "combined": [8, 9]}
        self.data = {
            "limits": {"raw": 3, "verified": 2},
            "images": {"a": [10, self.scores, self.options]},
        }

    def test_verified_positive(self):
        self.assertEqual(apply(self.prior, self.data), {"a": [10, 8, 9]})
        self.scores["raw"] = 0
        self.assertEqual(apply(self.prior, self.data), self.prior)
        self.scores["verified"] = 1
        with self.assertRaises(ValueError):
            apply(self.prior, self.data)

    def test_overlapping(self):
        del self.options["disjoint"]
        self.assertEqual(apply(self.prior, self.data), self.prior)
        self.options["disjoint"] = [9, 10]
        with self.assertRaises(ValueError):
            apply(self.prior, self.data)

    def test_live(self):
        old = np.ones((4, 4), bool)
        model = RankedInventory(None, None)
        proposal = ~old
        for raw, separate in [(0, True), (1, False), (1, True)]:
            model.inspect = Mock(
                return_value=({"disjoint": proposal} if separate else {}, {"raw": raw})
            )
            self.assertIs(
                model.predict(None, old), proposal if raw and separate else old
            )
