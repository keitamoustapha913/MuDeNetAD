from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from normal_parts import pose_shorter as sh


class ShorterTests(TestCase):
    def test_isolated_bright_return_does_not_extend_prefix(self):
        prob = np.array([0.9, 0.8, 0.99, 0.1, 0.1, 0.9, 0.1])
        self.assertEqual(sh.endpoint(prob), 3)

    def test_inventory_preserves_repeated_sizes(self):
        expected = np.array([12.0, 12.0, 18.0, 24.0])
        self.assertEqual(sh.remaining_length([11.0, 12.0, 24.0], expected), 18.0)
        self.assertEqual(sh.remaining_length([24.0, 19.0], expected), 12.0)
        self.assertEqual(sh.remaining_length([], expected), 24.0)

    def test_shortest_requires_both_observers(self):
        def row(n):
            return [(None, None, None, n, 0.9)]

        self.assertEqual(
            sh.limits([None, {42: row(13), 7: row(17)}, {42: row(15), 7: row(14)}]),
            (15, 0.9),
        )
        self.assertIsNone(sh.limits([None]))

    def test_confidence_and_spatial_disagreement(self):
        model = SimpleNamespace(span=4, sizes=np.array([20.0, 30.0]), inventory=(0, 1))

        def pair(y, confidence):
            return [
                (np.array([3.0, y]), np.array([1.0, 0.0]), 0.0, 12, confidence),
                (np.array([3.0, 40.0]), np.array([1.0, 0.0]), 0.0, 29, 0.99),
            ]

        def proposal(y, confidence, verify=True):
            return sh.proposals(
                {42: pair(12, 0.9), 7: pair(y, confidence)},
                model,
                (18, 0.8),
                (64, 64),
                verify=verify,
            )

        self.assertFalse(proposal(22, 0.9))
        self.assertFalse(proposal(12, 0.7))
        self.assertTrue(proposal(12, 0.7, False))
        mask = proposal(12, 0.9)[42]
        self.assertTrue(mask[12, 19])
        self.assertFalse(mask[12, 27])
        self.assertFalse(mask[40].any())

    def test_prior_area(self):
        self.assertTrue(sh.replace_area(0, 200, 600))
        self.assertTrue(sh.replace_area(900, 200, 600))
        self.assertFalse(sh.replace_area(100, 200, 600))
        self.assertFalse(sh.replace_area(900, 0, 600))
