import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_deficit_review import review


class DeficitReviewTests(unittest.TestCase):
    def setUp(self):
        self.free = np.ones((10, 10), bool)
        self.prior = np.eye(10, dtype=bool)
        self.compact = SimpleNamespace(boundary=self.free)
        self.types = SimpleNamespace(expected=np.array([2, 2]))
        self.masks = {"presence": self.prior, "count": self.free, "free": self.free}

    def check(self, prior):
        return review(self.compact, self.types, None, self.masks, prior)

    @patch("normal_parts.site_deficit_review.counts")
    def test_require_same_deficit_in_every_view(self, counts):
        counts.return_value = np.tile([1, 2], (4, 1))
        self.assertIs(self.check(self.prior), self.free)
        counts.return_value[-1] = [2, 1]
        self.assertIs(self.check(self.prior), self.prior)
        for group in ([2, 2], [0, 3], [1, 1], [3, 2]):
            counts.return_value = np.tile(group, (4, 1))
            self.assertIs(self.check(self.prior), self.prior)

    @patch("normal_parts.site_deficit_review.counts")
    def test_protect_later_damage_checks_and_unrelated_alarms(self, counts):
        for prior in (np.zeros_like(self.prior), ~self.prior, self.free):
            self.assertIs(self.check(prior), prior)
        self.masks["count"] = self.prior
        self.assertIs(self.check(self.prior), self.prior)
        counts.assert_not_called()
