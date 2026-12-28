import unittest

import numpy as np
import torch

from normal_parts import reciprocal_notch as notch


class NotchTest(unittest.TestCase):
    def test_interpolate_only_observed_rows(self):
        mask = np.zeros((68, 32), bool)
        self.assertIsNone(notch.profile(mask))
        mask[2:66, 3:29] = True
        mask[12:22, 10:] = False
        mask[16] = False
        depths, bounds = notch.profile(mask)
        self.assertEqual(bounds, (2, 66, 3, 29))
        self.assertEqual(depths.max(), 19)
        self.assertEqual(np.count_nonzero(depths), 10)

    def test_project_longest_run_at_boundary_on_mirrored_end(self):
        canvas = np.zeros((64, 80), bool)
        scores = np.zeros(64)
        scores[2] = 1
        scores[-10:] = 1
        notch.project(canvas[:, ::-1], (0, 64, 5, 20), scores)
        self.assertTrue(canvas[-10:, 60:75].all())
        self.assertEqual(canvas.sum(), 150)

    def test_training_is_isolated_from_test_profiles_and_rng(self):
        x = np.zeros((12, 64))
        x[10, 20:40] = 30
        state = torch.get_rng_state()
        scores = notch.predict(x, 10, 40, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(scores[10, 30], scores[:10].max())
        x[-1] = 100
        np.testing.assert_array_equal(scores[:-1], notch.predict(x, 10, 40, 42)[:-1])

    def test_compare_skips_existing_predictions_and_preserves_axis(self):
        normal = np.zeros((64, 120, 3), np.uint8)
        normal[:, 10:50, 2] = 200
        normal[:, 70:110, 2] = 200
        damaged = normal.copy()
        damaged[20:40, 70:100] = 0
        for axis in (False, True):
            good, bad = (x.swapaxes(0, 1) if axis else x for x in (normal, damaged))
            result = notch.compare(
                [good] * 5, [good], [good, bad, bad], axis, 3, [0, 0, 1], 42
            )
            for key in ("neural", "depth", "cut", "varied", "covered"):
                self.assertEqual(list(result[key]), [1])
                mask = result[key][1]
                self.assertEqual(mask.shape, good.shape[:2])
                oriented = mask.T if axis else mask
                self.assertTrue(oriented[30, 80])
                self.assertFalse(oriented[:, :60].any())
