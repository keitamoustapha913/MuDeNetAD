import unittest

import numpy as np
import torch

from normal_parts import site_edge_completion as edge


class EdgeCompletionTest(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((120, 180), "B")
        self.gray[10:110, 20:160] = 100

    def test_trace_has_opposing_sides_and_rejects_small_objects(self):
        lines, bounds, _ = edge.trace(self.gray, 18)
        np.testing.assert_array_equal(bounds, [10, 10, 20, 20])
        self.assertEqual(lines.shape, (4, 128))
        self.assertFalse(lines.any())
        self.gray[:90] = 0
        self.assertIsNone(edge.trace(self.gray, 18))
        self.gray[:] = 0
        self.assertIsNone(edge.trace(self.gray, 18))

    def test_rectangular_completion_has_signed_distances(self):
        record = edge.trace(self.gray, 18)

        def flat(inputs):
            return torch.zeros((4, 118))

        dist = edge.distance(flat, self.gray.shape, record)
        np.testing.assert_array_equal(dist >= 0, self.gray > 0)
        self.assertEqual(dist[10, 40], 0)
        self.assertEqual(dist[110, 60], -1)

    def test_bend_comes_from_affected_span(self):
        self.gray[10:28, 55:64] = 0
        sides = edge.trace(self.gray, 18)[2]
        mask = np.zeros_like(self.gray, bool)
        mask[10:30, 54:65] = True
        self.assertGreater(edge.bend(self.gray.shape, mask, sides), 15)
        self.assertEqual(
            edge.bend(self.gray.shape, np.roll(mask, 60, axis=1), sides), 0
        )

    def test_growth_stays_local_and_preserves_base(self):
        self.gray[10:50, 70:90] = 0
        base = np.zeros_like(self.gray, bool)
        base[24:42, 71:89] = True
        d = np.indices(self.gray.shape)[0] - 10
        result = edge.extend(self.gray, 18, base, d, 0, 3)
        self.assertTrue(result[base].all())
        self.assertTrue(result[15, 80])
        self.assertFalse(result[:11].any())
        self.assertFalse(result[:, 100:].any())

    def test_repeatable_training_preserves_random_state(self):
        lines = np.zeros((8, 4, 128), "f")
        before = torch.get_rng_state()
        a = edge.train(lines, 42, steps=2)
        b = edge.train(lines, 42, steps=2)
        torch.testing.assert_close(torch.get_rng_state(), before)
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y)
