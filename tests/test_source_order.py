import itertools
import unittest

import numpy as np
import torch

from normal_parts.soft_layout import OccupancyNet, examples


class SourceOrderTest(unittest.TestCase):
    def test_equal_shapes_different_content_and_different_role_counts(self):
        points = np.random.default_rng(42).normal(size=(30, 3, 2))
        a, y = examples(points)
        sources = [(a, y), (a, y + 1), examples(points[:, :2]), examples(points + 2)]
        state = torch.get_rng_state()
        expected = OccupancyNet.transfer(sources, 7, steps=9)
        for order in itertools.permutations(sources):
            actual = OccupancyNet.transfer(order, 7, steps=9)
            for x, z in zip(expected.parameters(), actual.parameters(), strict=True):
                self.assertTrue(torch.equal(x, z))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_empty_sources(self):
        with self.assertRaises(ValueError):
            OccupancyNet.transfer([], 42)

    def test_single_source_matches_previous_training(self):
        points = np.random.default_rng(7).normal(size=(30, 3, 2))
        sources = [examples(points)]
        a = OccupancyNet.fit(sources, 42, steps=10)
        b = OccupancyNet.transfer(sources, 42, steps=10)
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
