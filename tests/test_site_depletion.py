import unittest

import numpy as np
import torch

from normal_parts.site_depletion import Depletion, Mixture, deplete


class DepletionTests(unittest.TestCase):
    def test_constant_mixture_survives_thinning(self):
        samples = torch.ones((4, 60, 5))
        with torch.random.fork_rng(devices=[]):
            reduced = deplete(samples, count=6)
        np.testing.assert_array_equal(reduced[:, :5], 1)
        np.testing.assert_array_equal(reduced[:, 5:], 0)

    def test_learning_repeats_and_healthy_maximum_never_triggers(self):
        data = np.random.default_rng(42).standard_normal((17, 12, 16, 5)).astype("f")
        mask = np.ones((12, 16), bool)
        mask[:2] = False
        state = torch.random.get_rng_state()
        first = Mixture.learn(mask, data[:, mask], 12, 7, "learned")
        second = Mixture.learn(mask, data[:, mask], 12, 7, "learned")
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        np.testing.assert_array_equal(first.weights, second.weights)
        self.assertEqual(first.limit, second.limit)
        for field in data:
            self.assertLessEqual(first.score(field[mask]), first.limit)

    def test_changed_mixture_localizes_only_affected_region(self):
        healthy = np.full((10, 64, 96, 3), 120, "B")
        left = np.zeros((8, 12), bool)
        left[:, :6] = True
        model = Depletion.learn(
            [(left, 1), (~left, 2)], healthy[:8], healthy[8:], 42, "direct"
        )
        prior = np.zeros((64, 96), bool)
        self.assertFalse(model.predict(healthy[0], prior).any())
        image = healthy[0].copy()
        image[:, 8:32] = 255
        result = model.predict(image, prior)
        self.assertTrue(result[:, :48].all())
        self.assertFalse(result[:, 48:].any())
        self.assertIs(model.predict(None, result), result)

    def test_abstain_without_usable_region(self):
        healthy = np.zeros((4, 64, 96, 3), "B")
        self.assertIsNone(Depletion.learn([], healthy, healthy, 42, "direct"))
        self.assertIsNone(
            Depletion.learn(
                [(np.zeros((8, 12), bool), 0)], healthy, healthy, 42, "direct"
            )
        )
