import unittest

import numpy as np
import torch

from normal_parts.data import translate
from normal_parts.site_agreement import spatial_fit, spatial_loss
from normal_parts.site_agreement_check import overlap
from normal_parts.site_fixture import Fixture, coverage, motion


class FixtureTests(unittest.TestCase):
    def test_translation_inverse_and_flat_template(self):
        im = np.random.default_rng(42).normal(size=(128, 160)).astype("f")
        np.testing.assert_array_equal(motion(translate(im, (5, -3)), im), [-5, 3])
        np.testing.assert_array_equal(motion(im, np.zeros_like(im)), [0, 0])

    def test_exposure(self):
        im = np.random.default_rng(42).integers(10, 210, (128, 160, 3), dtype="B")
        f = Fixture.learn([im, im])
        a, _ = f.transform(im)
        b, shift = f.transform(im + 10)
        np.testing.assert_array_equal(shift, [0, 0])
        # Integer area resampling can round differently after a brightness change.
        self.assertAlmostEqual(float(np.median(b[1][..., :3] - b[2][..., :3])), 10)
        self.assertLess(np.abs(a[-1] - b[-1]).max(), 0.1)

    def test_crop_does_not_improve_recall(self):
        truth = np.zeros((20, 20), bool)
        truth[0, 0] = truth[0, -1] = True
        aligned = coverage(truth, (1, 0))
        self.assertEqual(aligned.sum(), 1)
        s = np.zeros((1, 10, 10))
        s[0, 0, 0] = 5
        self.assertEqual(overlap(s, aligned, original_area=2)[0], 0.5)

    def test_spatial_loss_compares_only_within_photo(self):
        z = torch.randn(2, 3, 100)
        torch.testing.assert_close(
            spatial_loss(z), spatial_loss(z + torch.tensor([4.0, -2.0])[:, None, None])
        )
        better = z.clone()
        better[:, 1:] += 1
        self.assertLess(spatial_loss(better), spatial_loss(z))
        g = np.random.default_rng(42).normal(size=(3, 3, 5, 5, 10)).astype("f")
        a, b = [spatial_fit([g], 42, steps=4) for _ in range(2)]
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y)
