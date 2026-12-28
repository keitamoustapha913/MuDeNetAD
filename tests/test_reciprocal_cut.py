import unittest

import numpy as np
import torch

from normal_parts import reciprocal_cut as cut


class CutTest(unittest.TestCase):
    def test_sample_preserves_narrow_rows_without_background(self):
        image = np.zeros((80, 40, 3), np.uint8)
        image[8:72, 8:32, 2] = 200
        image[10, 8:32, 2] = 0
        image[:, 0, 0] = 255
        data = cut.sample(image, (8, 72, 8, 32), 100)
        self.assertEqual(data.shape, (64, 24))
        self.assertFalse(data[2].any())
        self.assertEqual(data.sum(), 63 * 24)

    def test_corruption_matches_removed_rows_and_preserves_input(self):
        clean = torch.ones((50, 64, 24))
        damaged, target = cut.corrupt(clean)
        self.assertTrue(torch.equal(target, (damaged == 0).any(2)))
        self.assertTrue((damaged.diff(dim=2) <= 0).all())
        self.assertTrue((target.sum(1) >= 2).all())
        self.assertTrue((target.sum(1) <= 32).all())
        self.assertTrue(clean.all())

    def test_obscuring_strip_preserves_target_and_input(self):
        target = torch.zeros((30, 64), dtype=torch.bool)
        target[:, 18:38] = True
        damaged = torch.zeros(30, 64, 24)
        before = target.clone()
        covered = cut.obscure(damaged, target)
        self.assertTrue(torch.equal(before, target))
        self.assertFalse(damaged.any())
        self.assertFalse(covered[:, :, :12].any())
        self.assertFalse(covered[~target].any())
        self.assertTrue(covered.any())

    def test_pose_variation_never_wraps(self):
        clean = torch.zeros(30, 64, 24)
        clean[:, :, 0] = 1
        varied = cut.shear(clean)
        self.assertFalse(varied[:, :, 7:].any())
        self.assertTrue(torch.equal(varied[:, 32], clean[:, 32]))

    def test_predictions_do_not_depend_on_other_test_samples(self):
        samples = np.ones((12, 64, 24), "f")
        samples[10, 20:36, 3:] = 0
        state = torch.get_rng_state()
        scores = cut.predict(samples, 10, 42, steps=60, augment=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(scores[10, 25], scores[:10].max())
        samples[-1] = 0
        np.testing.assert_array_equal(
            scores[:-1], cut.predict(samples, 10, 42, steps=60, augment=True)[:-1]
        )
