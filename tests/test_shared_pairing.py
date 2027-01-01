import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts import shared_pairing as pair


def shaft(x, y, band=14):
    u = np.array([1.0, 0.0])
    return pair.Shaft(np.array([x, y]), u, u, band, np.zeros(6, "f"))


class PairTests(unittest.TestCase):
    def test_require_two_distinct_tracks(self):
        a = shaft(10, 20)
        self.assertFalse(pair.eligible([a], 14, 1))
        self.assertFalse(pair.eligible([a, shaft(40, 22)], 14, 1))
        self.assertFalse(pair.eligible([a, shaft(10, 60, 10)], 14, 1))
        self.assertTrue(pair.eligible([a, shaft(10, 60)], 14, 1))

    def test_pair_confidence_uses_weaker_member(self):
        net = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Softmax(-1))
        model = net, torch.zeros(2), torch.ones(2)
        x = np.array([[10.0, 0.0], [8.0, 0.0]], "f")
        self.assertEqual(pair.agreement(model, x), 8.0)
        self.assertEqual(pair.agreement(model, x[::-1].copy()), 8.0)
        x[0] = [0.0, 10.0]
        self.assertEqual(pair.agreement(model, x), -8.0)

    def test_outline_highlights_only_difference(self):
        model = SimpleNamespace(scale=1.0, ends=(90, 140))
        m = pair.paint([shaft(10, 25), shaft(10, 80)], (100, 190), model)
        self.assertTrue(m[25, 125] and m[80, 125])
        self.assertFalse(m[:, :99].any() or m[:, 151:].any())

    def test_find_repeating_texture(self):
        image = np.zeros((100, 230), "B")
        x = np.arange(145)
        image[40:61, 30:175] = 140 + 55 * np.cos(2 * np.pi * x * 14 / 64)
        r = pair.scan(
            image, (np.array([20, 50]), np.array([1.0, 0.0])), 1.0, (100, 151)
        )
        self.assertEqual(r.band, 14)
        self.assertTrue(np.isfinite(r.features).all())

    def test_absent_model_and_existing_mask(self):
        self.assertIsNone(pair.Pairing.learn(None, [], [], 42))
        prior = np.eye(10, dtype=bool)
        model = pair.Pairing(None, 0, None, 0, 0, 0)
        self.assertTrue(all(v is prior for v in model.options(None, prior).values()))
