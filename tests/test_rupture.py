import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.rupture import Surface, disrupt


class SurfaceTests(unittest.TestCase):
    def test_intervention_preserves_location_and_clean_pixels(self):
        im = np.full((64, 64, 3), 128, np.uint8)
        changed = False
        for seed in range(10):
            a, x = disrupt(im, np.random.default_rng(seed))
            b, y = disrupt(im, np.random.default_rng(seed), paired=False)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(a[x == 0], im[x == 0])
            self.assertTrue(x.max() > 0.5)
            changed |= bool((a != b).any())
        self.assertTrue(changed)

    def test_preserve_previous_warning(self):
        mask = np.eye(16, dtype=bool)
        self.assertIs(Surface().predict(None, mask), mask)

    @patch("normal_parts.rupture.region", return_value=None)
    def test_no_recurring_material(self, region):
        self.assertIsNone(Surface.learn([], [], (42, 7)))

    def test_strongest_connected_area(self):
        from normal_parts.rupture import measure

        x = np.zeros((20, 20), "f")
        x[2:5, 3:6] = 2
        x[12, 12] = 10
        score, mask = measure(x)
        self.assertEqual(score, 18)
        self.assertEqual(mask.sum(), 9)
        self.assertFalse(mask[12, 12])
        self.assertFalse(measure(-x)[1].any())

    def test_calibration_suppresses_recurring_responses(self):
        from normal_parts.rupture import calibrate, limits

        f = np.full((30, 30), -5, "f")
        f[:15] = 2
        bias, cal = calibrate([f, f])
        self.assertEqual(bias[0, 0], 4)
        self.assertEqual(bias[-1, -1], 0)
        self.assertGreater(limits(cal)[0], limits(cal)[1])
        with self.assertRaises(ValueError):
            limits([[1, np.nan]])

    def test_replay_preserves_prior_and_enforces_threshold(self):
        from normal_parts.rupture_results import replay

        rows = {"a": {"x": [10, 0, 0], "y": [10, 2, 5], "z": [10, 0, 0]}}
        rec = {
            "cal": [[5, 7]],
            "images": {k: [10, [[5, 1, 1], [8, 6, 9]]] for k in rows["a"]},
        }
        rec["images"]["z"][1][1][0] = 7
        out = replay(rows, {"a": rec}, {"a"})
        self.assertEqual(out["a"], {**rows["a"], "x": [10, 6, 9]})
        self.assertEqual(replay(rows, {"a": rec}, {"a"}, "raw"), rows)
        with self.assertRaises(ValueError):
            replay(rows, {}, {"a"})
