import unittest

import numpy as np
import torch

from normal_parts import shared_secondspan as spans


class SecondSpanTest(unittest.TestCase):
    def test_equal_totals_different_arrangements(self):
        one = np.zeros((80, 100), "f")
        one[30:35, 20:60] = 1
        two = np.zeros_like(one)
        two[10:15, 10:30] = 1
        two[60:65, 60:80] = 1
        self.assertEqual(one.sum(), two.sum())
        for turns in range(4):
            self.assertLess(spans.remaining(np.rot90(one, turns), 40, 6, 1), 2)
            self.assertGreater(spans.remaining(np.rot90(two, turns), 40, 6, 1), 90)

    def test_remove_compact_explanations(self):
        field = np.ones((20, 30), "f")
        cleaned = spans.exclude(field, np.array([[5, 8], [14, 20]]), 3)
        self.assertEqual(cleaned[5, 11], 0)
        self.assertEqual(cleaned[14, 20], 0)
        self.assertEqual(cleaned[5, 12], 1)
        self.assertTrue(field.all())

    def test_texture_has_no_signal_on_flat_surface(self):
        a = spans.texture(np.full((80, 60, 3), 128, "B"), 4)
        self.assertEqual(a.shape, (20, 15, 12))
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(abs(a).max(), 0.0001)
        self.assertIsNone(spans.Remainder.learn(None, [], [], 42))

    def test_network_uses_pseudo_labels_and_respects_enclosure(self):
        x = np.zeros((4, 10, 10, 2), "f")
        x[:, :, 5:, 0] = 1
        y = x[:, :, :, 0] > 0
        area = np.ones((10, 10), "B")
        area[0] = 0
        state = torch.random.get_rng_state()
        net = spans.train(x, [y[0], None, y[2], y[3]], area, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        predicted = spans.infer(net, x, area)
        self.assertFalse(predicted[:, 0].any())
        np.testing.assert_array_equal(predicted[:, 1:] > 0.5, y[:, 1:])
