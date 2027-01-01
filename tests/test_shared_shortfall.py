import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts import shared_shortfall as sf


def strip(position):
    image = np.full((49, 207), 40, "f")
    image[14:35, : 26 + position] = 180
    return np.array([4.0, 40.0]), np.array([1.0, 0.0]), 0.98, 90.0, image


class ShortfallTests(unittest.TestCase):
    def test_measure_without_enforcing_pair(self):
        tips = sf.locate([strip(65), strip(65)], None)
        self.assertEqual(len(tips), 2)
        for t in tips:
            self.assertLessEqual(abs(t.position - 65), 2)
            self.assertTrue(sf.early(t, [100, 151]))

    def test_normal_ends_are_not_early(self):
        for t in sf.locate([strip(100), strip(151)], None):
            self.assertFalse(sf.early(t, [100, 151]))

    def test_partner_determines_extent(self):
        tip, other = sf.locate([strip(65), strip(150)], None)
        ends = (100, 151)
        self.assertEqual(sf.extent(tip, [tip, other], ends), 151)
        other.origin += 40
        self.assertEqual(sf.extent(tip, [tip, other], ends), 100)
        other.position = 100
        self.assertEqual(sf.extent(tip, [tip, other], ends), 151)

    def test_rotated_outline(self):
        t = sf.locate([strip(65)], None)[0]
        t.axis = np.array([0.0, 1.0])
        m = np.zeros((200, 50), bool)
        sf.paint(m, t, 100, 1)
        self.assertTrue(m[120, 4])
        self.assertFalse(m[90, 4])
        self.assertFalse(m[155, 4])

    def test_training_uses_confident_healthy_tips(self):
        rows = [[strip(100), strip(151), strip(65)]] * 5
        rng = torch.random.get_rng_state()
        net, count = sf.train(rows, [100, 151], 42)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(count, 10)
        tip = sf.locate([strip(65)], net)[0]
        self.assertLess(abs(tip.position - 65), 6)

    def test_no_candidates(self):
        self.assertEqual(sf.locate([], None), [])
        self.assertEqual(sf.train([], [100, 151], 7), (None, 0))
        self.assertIsNone(sf.Shortfall.learn(None, [], [], 7))

    def test_inspector_does_not_use_brightness_fallback(self):
        prior = np.zeros((10, 10), bool)
        base = SimpleNamespace(predict=lambda image: prior)
        methods = SimpleNamespace(
            options=lambda image, mask: {"complete": prior, "fallback": ~prior}
        )
        self.assertFalse(sf.Inspector(base, methods).predict(None).any())

    def test_leave_prior_unchanged(self):
        m = np.eye(10, dtype=bool)
        check = sf.Shortfall(None, None, 1, (), None, 0, {})
        self.assertTrue(all(v is m for v in check.options(None, m).values()))
