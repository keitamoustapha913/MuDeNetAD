import unittest

import numpy as np
import torch

from normal_parts.shared_site_contact import (
    classifier,
    remainder,
    segment,
    simulate,
    templates,
    train,
)


class ContactTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(12, 32, 32)
        self.x[:, 14:18, 8:24] = 1
        self.x[:, 10:22, 8:11] = 1

    def test_synthetic_target_excludes_intact_pairs_and_background(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            for uniform in (False, True):
                pair, target = simulate(self.x, uniform)
                self.assertTrue((target <= pair).all())
                self.assertEqual(target[::3].sum(), 0)
                self.assertGreater(target.sum(), 0)

    def test_template_removes_familiar_part(self):
        crop = self.x[0].numpy().copy()
        crop[14:18, 24:28] = 1
        residual = remainder(crop, templates(self.x))
        self.assertFalse(residual[15, 12])
        self.assertTrue(residual[15, 27])

    def test_border_crop_is_clipped_to_component(self):
        im = np.zeros((80, 80, 3), "B")
        im[:20, :20, 2] = 255
        im[-20:, -20:, 2] = 255
        for threshold, expected in [
            (99, im[:, :, 2] > 0),
            (100, np.zeros((80, 80), bool)),
        ]:
            count, mask = segment(
                im, 80, 32, threshold, lambda x: np.ones_like(x, bool)
            )
            self.assertEqual(count, 2)
            np.testing.assert_array_equal(mask, expected)

    def test_deterministic_mask_with_fixed_seed(self):
        def run():
            model = train(self.x, 42, steps=2)
            with torch.no_grad():
                return classifier(model)(self.x[0].numpy())

        np.testing.assert_array_equal(run(), run())
