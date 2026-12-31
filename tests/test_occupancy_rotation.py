import unittest
from unittest.mock import patch

import numpy as np
import torch

from occupancy_rotation import calibrate, fit
from occupancy_rotation_audit import METHODS, assess


class RotationTest(unittest.TestCase):
    def test_repeatable_and_local_random_draws(self):
        image = np.zeros((30, 30), "B")
        image[4:10, 8:24] = 255
        data = [(image, image > 0)]
        before = torch.random.get_rng_state()
        a, b = (fit(data, 42, steps=2) for _ in range(2))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_calibration_uses_normal_contours(self):
        with patch("occupancy_rotation.field", return_value=np.array([[0.66, 0.56]])):
            t, default, best = calibrate(None, [(None, np.array([[1, 0]]))])
            self.assertAlmostEqual(t, 0.6)
            self.assertEqual(best, 1)
            self.assertGreater(best, default)
        with self.assertRaises(ValueError):
            calibrate(None, [])

    def test_subset_validation(self):
        base = {"a": [10, 8, 11], "good": [0, 0, 0]}
        live = {"a": [10, 8, 10]}
        rows = {"a": {k: [10, 8, 10] for k in METHODS}}
        rows["a"]["support"] = [10, 9, 13]
        self.assertEqual(len(list(assess(base, live, rows))), 6)
        rows["a"]["rotated"] = [10, 5, 11]
        with self.assertRaisesRegex(ValueError, "subset"):
            list(assess(base, live, rows))
