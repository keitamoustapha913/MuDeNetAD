import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_recheck import compare, options
from normal_parts.site_twin import Twin


class RecheckTest(unittest.TestCase):
    def setUp(self):
        span = SimpleNamespace(
            weak=1.0, limits=(np.array([57, 85]), 7, 2.4), dense=None
        )
        self.t = Twin(span, None, None, (59, 16, 27, 19), (0, 9, 13, 31))
        y, x = np.mgrid[:49, :106]
        self.axes = np.stack([np.stack([x * 2 + 10, y + i * 60], -1) for i in range(3)])
        self.prior = np.zeros((180, 240), bool)
        self.prior[:8, :8] = True
        self.empty = np.zeros_like(self.prior)
        self.scores = np.array([3, 2, 0.5])

    def check(self, ends=(57, 85, 57), logits=(-7, 7, -7)):
        return compare(
            self.t,
            self.prior.shape,
            self.scores,
            self.axes,
            np.array(ends),
            np.array(logits),
        )

    def test_require_two_lengths_and_consistent_classification(self):
        self.assertEqual(self.check(), 2)
        self.assertEqual(self.check((85, 57, 57), (6, -6, -6)), 2)
        self.assertEqual(self.check((57, 57, 57)), 0)
        self.assertEqual(self.check((38, 85, 57)), 0)
        self.assertEqual(self.check(logits=(6, 7, -7)), 0)
        self.scores[1] = 0.9
        self.assertEqual(self.check(), 0)

    def test_distinguish_third_part_and_repeat_detection(self):
        self.scores[2] = 1.5
        self.assertEqual(self.check(), 3)
        self.axes[2] = self.axes[0]
        self.assertEqual(self.check(), 2)
        self.axes[1] = self.axes[0]
        self.assertEqual(self.check(), 0)

    def test_shared_location_cannot_count_twice(self):
        self.axes[1, 24, 5] = self.axes[0, 24, 5]
        self.assertEqual(self.check(), 0)

    def test_protect_non_length_predictions(self):
        for early, dense in [(self.prior, self.prior), (self.empty, self.empty)]:
            out = options(self.t, None, None, self.prior, early, dense)
            self.assertTrue(all(x is self.prior for x in out))

    def run_options(self, counts, candidate):
        debris = Mock()
        debris.options.return_value = [candidate]
        with (
            patch(
                "normal_parts.site_recheck.extent_dense.observe",
                return_value=(self.scores, None, self.axes),
            ),
            patch("normal_parts.site_recheck.directions", return_value=[(), ()]),
            patch("normal_parts.site_recheck.compare", side_effect=counts),
        ):
            return options(self.t, debris, None, self.prior, self.empty, self.prior)

    def test_one_confirmed_pair_can_clear_without_extra_part(self):
        self.assertFalse(self.run_options([2, 0], self.empty)[-1].any())
        self.assertIs(self.run_options([0, 0], self.empty)[-1], self.prior)

    def test_third_part_prevents_clear_and_reopens_debris_search(self):
        self.assertIs(self.run_options([2, 3], self.empty)[-1], self.prior)
        candidate = ~self.prior
        out = self.run_options([3, 2], candidate)
        self.assertIs(out[-2], self.prior)
        self.assertIs(out[-1], candidate)
