import unittest

import numpy as np

from normal_parts.site_imprint import Imprint, connected, orientation, refine


class ImprintTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[4, 4, 0.5], [12, 17, 0.9], [10, 10, 0.3], [7, 7, 0.4]])
        self.outline = (np.ones((8, 12), bool), 2)

    def test_quarter_turn_and_shift(self):
        mask = orientation((42, 40), self.rows, (1, -2), (0.8, 0.1), self.outline)
        self.assertEqual(mask.sum(), 96)
        self.assertTrue(mask[17:29, 9:17].all())

    def test_no_turn_without_confidence_and_advantage(self):
        for lim in [(0.95, 0.1), (0.8, 0.5)]:
            self.assertIsNone(
                orientation((42, 40), self.rows, (0, 0), lim, self.outline)
            )
        self.rows[2, 2] = 1.0
        self.assertIsNone(
            orientation((42, 40), self.rows, (0, 0), (0.8, 0.1), self.outline)
        )

    def test_connected_only(self):
        field = np.zeros((25, 25), "f")
        field[5:10, 5:10] = 8
        field[16:19, 16:19] = 8
        seed = np.zeros_like(field, bool)
        seed[4:6, 5] = True
        self.assertEqual(connected(field, seed, 3).sum(), 25)

    def test_direction_of_change(self):
        mean = np.full((1, 40, 40, 3), 120, "f")
        scale = np.zeros_like(mean)
        seed = np.zeros((40, 40), bool)
        seed[18:21, 18:21] = True
        raw = seed.copy()
        for value in (220, 10):
            im = mean[0].copy()
            im[10:30, 10:30] = value
            z = refine((im, np.eye(2, 3, dtype="f")), mean, scale, seed, raw)
            if value > 120:
                self.assertIs(z, raw)
            else:
                self.assertGreater(z.sum(), seed.sum())

    def test_skip_missing_component(self):
        self.assertIsNone(Imprint.learn(None, [], [], 42))
