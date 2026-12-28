import unittest

import numpy as np
import torch

from normal_parts import reciprocal_tilt as tilt


class TiltTest(unittest.TestCase):
    def test_learn_shared_correction_with_unseen_positions(self):
        rng = np.random.default_rng(42)
        pose = rng.uniform(-1, 1, (120, 2))
        attachment = rng.uniform(-15, 15, (120, 1))
        x = np.zeros((120, 2, 6))
        x[:, :, 1] = attachment + pose * 6
        x[:, :, 3] = pose
        state = torch.get_rng_state()
        y = tilt.offsets(x, 100, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertLess(np.abs(y[100:, 0] - y[100:, 1]).mean(), 0.5)
        x[100:, 0, 1] += 20
        changed = tilt.offsets(x, 100, 42)
        np.testing.assert_allclose(changed[:100], y[:100])
        np.testing.assert_allclose(changed[100:, 0] - y[100:, 0], 20, atol=1e-4)

    def test_reject_out_of_range_tilt_and_reach(self):
        x = np.ones((4, 2, 6))
        x[:, :, 1] = 10
        x[2, 0, 3] = 2
        x[3, 1, 1] = 30
        np.testing.assert_array_equal(
            tilt.supported(x, np.arange(4) < 2, 9), [True, True, False, False]
        )

    def test_measure_requires_visible_color_and_contact(self):
        im = np.zeros((80, 240, 3), np.uint8)
        direction = np.array([1.0, -0.5, -0.5])
        self.assertIsNone(tilt.measure(im, direction, 90, 6))
        im[20:60, 25:70, 2] = 210
        self.assertIsNone(tilt.measure(im, direction, 90, 6))
        im[30:36, 70:, 0] = 200
        result = tilt.measure(im, direction, 90, 6)
        self.assertAlmostEqual(result[1], 32, delta=1)
        self.assertAlmostEqual(result[2], 39.5, delta=1)

    def test_interval_moves_with_attachment(self):
        pair = np.array([[10, 12], [12, 30]])
        mask = tilt.outline(pair, np.array([-5, 5]), 2, (48, 100))
        self.assertTrue(mask[12, 10] and mask[30, 87])
        self.assertFalse(mask[:, :10].any() or mask[:, 88:].any())
        self.assertIsNone(tilt.outline(pair, np.array([-5, 5]), 2, (48, 20)))
