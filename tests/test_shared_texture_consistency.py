import unittest

import numpy as np
import torch

from normal_parts.shared_texture_consistency import (
    Review,
    describe,
    strongest,
    support,
    surface,
    swap,
    train,
)
from normal_parts.shared_texture_consistency_audit import stages


class TextureTest(unittest.TestCase):
    def test_constant_surface_has_finite_features(self):
        image = np.full((99, 152, 3), 75, "B")
        a = describe(image)
        self.assertEqual(a.shape, (110, 160, 40))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a[:, :, 0], 75)
        np.testing.assert_array_equal(surface(image)[0], 0)

    def test_swaps_keep_channel_statistics_together(self):
        x = torch.arange(16).reshape(2, 8)
        m = torch.arange(8)[None] >= 4
        mixed = swap(x, m)
        self.assertTrue(torch.equal(mixed[:, :4], x[:, :4]))
        self.assertTrue(torch.equal(mixed[:, 4:], x.flip(0)[:, 4:]))

    def test_reproducible_without_modifying_global_state(self):
        rows = torch.linspace(-1, 1, 1600).reshape(40, 40)
        state = torch.get_rng_state()
        one = train(rows, 7, 2)
        two = train(rows, 7, 2)
        self.assertTrue(torch.equal(one(rows), two(rows)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_exclude_dark_and_persistently_textured_areas(self):
        samples = np.zeros((4, 4, 80, 80), "f")
        samples[:, 2, :, 20:] = 90
        samples[:, 0, :, 60:] = 10
        inside = support(samples)
        self.assertTrue(inside[40, 40])
        self.assertFalse(inside[40, 18])
        self.assertFalse(inside[40, 65])
        self.assertFalse(inside[0].any())

    def test_strongest_uses_sum_and_ignores_background(self):
        x = np.zeros((40, 60), "f")
        self.assertFalse(strongest(x)[1].any())
        x[3:11, 4:12] = 1
        x[35, 50] = 100
        score, out = strongest(x)
        self.assertEqual(score, 100)
        self.assertEqual(out.sum(), 1)
        self.assertTrue(out[35, 50])

    def test_calibration_and_weighting(self):
        sample = np.zeros((4, 60, 60), "f")
        sample[2] = 80
        sample[3] = 150
        maps = {"joint": np.zeros((60, 60), "f"), "distance": np.zeros((60, 60), "f")}
        review = Review(sample[None], [maps])
        review.calibrate([sample], [maps])
        self.assertFalse(
            any(m.any() for m in review.predict(sample, maps, (60, 60)).values())
        )
        sample[0, 25:34, 25:34] = 10
        maps["joint"][25:34, 25:34] = -4
        masks = review.predict(sample, maps, (120, 120))
        self.assertTrue(masks["texture"].any())
        self.assertFalse(masks["weighted"].any())
        self.assertEqual(masks["weighted"].shape, (120, 120))

    def test_texture_audit_bounds_every_prediction(self):
        sample = np.zeros((4, 60, 60), "f")
        sample[2] = 80
        sample[3] = 150
        maps = {"joint": np.zeros((60, 60), "f"), "distance": np.zeros((60, 60), "f")}
        review = Review(sample[None], [maps])
        review.calibrate([sample], [maps])
        sample[0, 25:34, 25:34] = 10
        sample[1, 26:30, 26:32] = 190
        maps["joint"][28:35, 30:34] = -4
        _, bright, active, closed = stages(sample, review.inside > 0, review.peak)
        self.assertFalse(bright[27, 28])
        self.assertTrue(active[25, 25])
        pred = review.predict(sample, maps, (60, 60))
        for method in ("texture", "weighted"):
            self.assertTrue(pred[method].any())
            self.assertFalse((pred[method] & ~closed).any())
