import unittest

import numpy as np
import torch

from normal_parts.site_micro import SIDE, codes, evidence, examples, fields, fit, lookup


class MicroTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = np.zeros((SIDE, SIDE, 3), np.uint8)
        cls.img[:20, :20] = [0, 255, 255]
        cls.tables = lookup([cls.img])

    def test_bins_no_channel_overflow(self):
        im = np.array([[[255, 255, 255], [0, 255, 0], [0, 0, 255]]], np.uint8)
        for n in (32, 64):
            np.testing.assert_array_equal(
                codes(im, n), [[n**3 - 1, n * (n - 1), n - 1]]
            )

    def test_distinguishes_unseen_colour_from_displaced_colour(self):
        im = self.img.copy()
        im[50, 50] = im[0, 0]
        im[50, 51] = [255, 0, 0]
        x = evidence(self.tables, im)
        self.assertEqual(x[50, 50, 0], 0)
        self.assertGreater(x[50, 50, 2], 0)
        self.assertGreater(x[50, 51, 0], 0)
        self.assertEqual(x[0, 0, 2], 0)

    def test_normal_controls_and_seeded_training(self):
        original = self.img.copy()
        x, y = examples(self.tables, [self.img] * 3)
        np.testing.assert_array_equal(self.img, original)
        self.assertFalse(y[::4].any())
        self.assertTrue((y[1::4].sum((1, 2)) > 0).all())
        models = [fit([(x, y)], 7, steps=2) for _ in range(2)]
        with torch.no_grad():
            torch.testing.assert_close(models[0](x), models[1](x))
        scores = fields(self.tables, [self.img], {"net": models[0]})
        self.assertEqual(scores["net"].shape, (1, SIDE, SIDE))

    def test_supplement_never_erases_prior(self):
        from normal_parts.site_micro import inspect

        net = torch.nn.Conv2d(4, 1, 1, bias=False)
        with torch.no_grad():
            net.weight.zero_()
            net.weight[0, 0] = 1
        blank = np.zeros(self.img.shape[:2], bool)
        changed = self.img.copy()
        changed[50:56, 60:66] = [255, 0, 0]
        prior = blank.copy()
        prior[0, 0] = True
        a, b, c = inspect(
            [blank, blank, prior],
            net,
            self.tables,
            [self.img] * 2,
            [self.img, changed, changed],
        )
        self.assertFalse(a.any())
        self.assertEqual(b.sum(), 36)
        np.testing.assert_array_equal(c, prior)

    def test_agreement_rejects_local_change_when_global_palette_matches(self):
        from normal_parts.site_micro import inspect

        net = torch.nn.Conv2d(4, 1, 1, bias=False)
        with torch.no_grad():
            net.weight.zero_()
            net.weight[0, 2] = 1
        blank = np.zeros(self.img.shape[:2], bool)
        changed = self.img.copy()
        changed[50:56, 60:66] = self.img[0, 0]
        args = [blank], net, self.tables, [self.img] * 2, [changed]
        self.assertTrue(next(inspect(*args, confirm=False)).any())
        self.assertFalse(next(inspect(*args)).any())
