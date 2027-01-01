import unittest

import numpy as np
import torch

from context_weave import crop, errors, fit, maps, observe


class WeaveTest(unittest.TestCase):
    def test_constant(self):
        im = np.full((64, 80, 3), 122, np.uint8)
        x = observe(im)
        self.assertEqual(x.shape, (16, 20, 14))
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(float(x[:, :, 1:].abs().max()), 0)

    def test_denoiser(self):
        x = torch.arange(14 * 120).reshape(120, 14).float()
        rng = torch.random.get_rng_state()
        a, b = [errors(fit(x, 7, steps=3), x) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_smoothing(self):
        a = np.ones((20, 20, 14), "f")
        a[:, :, 0] = 15
        f = maps(a)
        np.testing.assert_allclose(f[:3], 2)
        np.testing.assert_allclose(f[3:], 15)

    def test_crop(self):
        a = np.zeros((23, 23), "f")
        a[1:4, 1:4] = 5
        a[2, 2] = 12
        a[20, 20] = 4
        self.assertEqual(crop(a, 3, "full").sum(), 9)
        self.assertEqual(crop(a, 3, "half").sum(), 1)
        self.assertFalse(crop(a, 14, "full").any())


class ConfirmationTests(unittest.TestCase):
    def test_strict_witness(self):
        from unittest.mock import Mock

        from context_weave import ConfirmedReview

        review, witness = Mock(), Mock()
        obj = ConfirmedReview(review, witness)
        old = np.eye(2, dtype=bool)
        new = ~old
        review.propose.return_value = {"full": new}
        witness.options.return_value = (np.array([2, 1]), {})
        self.assertIs(obj.refine(None, old), old)
        witness.options.return_value = (np.array([2, 1.1]), {})
        self.assertIs(obj.refine(None, old), new)
        review.propose.return_value = {}
        self.assertIs(obj.refine(None, old), old)

    def test_separate_starts(self):
        from context_weave import ConfirmedReview

        with self.assertRaises(ValueError):
            ConfirmedReview.learn([], [], (1, 2), (2, 3))
