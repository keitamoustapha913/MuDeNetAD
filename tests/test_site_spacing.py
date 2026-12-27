import unittest

import numpy as np
import torch

from normal_parts.peak_set import Population
from normal_parts.site_spacing import count, distances, fit, resolve, score


class SpacingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(26)
        rows = np.zeros((80, 21, 3))
        rows[:, :, 0] = np.sort(rng.normal(10, 1, (80, 21)), axis=1)[:, ::-1]
        rows[:, :3, 0] += 10
        rows[:, :3, 1:] = np.array([[10, 10], [100, 10], [10, 100]]) + rng.normal(
            size=(80, 3, 2)
        )
        cls.train = rows[:48]
        cls.val = rows[48:]
        cls.net = fit(cls.train[:, :, 0])

    def test_learned_count_overrides_proposal(self):
        old = Population(5, 6, 0, 0)
        route, pop, centers = resolve(self.net, old, self.train, self.val)
        self.assertEqual(route, "stationary")
        self.assertEqual(pop.count, 3)
        self.assertEqual(centers.shape, (3, 2))
        self.assertGreater(pop.cutoff, 10)

    def test_count_requires_an_independent_training_subset(self):
        rows = self.train.copy()
        rows[np.arange(len(rows)) % 12 != 0, :, 0] = 1
        old = Population(5, 3, 12, 2)
        route, _, centers = resolve(self.net, old, rows, self.val)
        self.assertEqual(route, "spatial")
        self.assertIsNone(centers)

    def test_mobile_with_same_count(self):
        rng = np.random.default_rng(16)
        rows = self.val.copy()
        rows[:, :3, 1:] = rng.uniform(0, 200, (len(rows), 3, 2))
        old = Population(5, 3, 12, 2)
        route, pop, _ = resolve(self.net, old, self.train, rows)
        self.assertEqual(route, "mobile")
        self.assertEqual(pop.count, 3)

    def test_uninformative_or_absent_peaks(self):
        for v in (0.0, -1.0, 1.0):
            self.assertEqual(count(self.net, np.full_like(self.val, v)), (0, 0.0))

    def test_separation_ignores_units_and_image_order(self):
        pair = self.val[:, [3, 2], 0]
        self.assertAlmostEqual(
            score(self.net, pair), score(self.net, pair[::-1] * 4 + 3), places=5
        )

    def test_distance_order_does_not_depend_on_detection_order(self):
        centers = self.train[0, :3, 1:]
        points = self.val[:, :3, 1:]
        np.testing.assert_array_equal(
            distances(centers, points), distances(centers, points[:, ::-1])
        )

    def test_fit_does_not_change_subsequent_training(self):
        state = torch.get_rng_state()
        fit(self.train[:, :, 0], seed=7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
