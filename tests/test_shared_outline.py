import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_outline import corrupt, crop, fit, refine, samples, validation


class OutlineTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((200, 200, 3), "B")
        cv.circle(self.im, (100, 100), 20, (255, 255, 255), -1)
        self.bank = list(samples([self.im]))

    def test_extract(self):
        self.assertEqual(len(self.bank), 1)
        gray, mask = self.bank[0]
        self.assertEqual(gray.shape, (64, 64))
        self.assertEqual(mask[32, 32], 1)
        self.assertEqual(mask[0, 0], 0)

    def test_corruption(self):
        m = self.bank[0][1]
        clean = m.copy()
        for i in range(10):
            a = corrupt(m, np.random.default_rng(i))
            self.assertTrue(a.any())
            np.testing.assert_array_equal(a, corrupt(clean, np.random.default_rng(i)))
        np.testing.assert_array_equal(m, clean)

    def test_fit(self):
        state = torch.get_rng_state()
        net = fit(self.bank, 9, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        n, metrics = validation(self.bank, net)
        self.assertEqual(n, 1)
        self.assertTrue(np.all((metrics >= 0) & (metrics <= 1)))
        a = refine(net, self.im, self.im[..., 0] > 0)
        self.assertEqual(a.dtype, bool)
        self.assertFalse(a[:50].any())

    def test_unavailable(self):
        for m in [np.zeros((200, 200), bool), np.ones((200, 200), bool)]:
            self.assertIsNone(crop(self.im, m))
            self.assertIs(refine(None, self.im, m), m)
        with self.assertRaises(ValueError):
            validation([], None)

    def test_recenter(self):
        from normal_parts.shared_outline import recentered, threshold

        net = fit(self.bank, 9, steps=2, recrop=True)
        self.assertTrue(np.isfinite(recentered(self.bank, net)).all())
        m = self.im[..., 0] > 0
        self.assertGreater((m & threshold(self.im, m)).sum(), m.sum() * 0.85)
        with self.assertRaises(ValueError):
            fit([], 1)

    def test_polarity(self):
        from normal_parts.shared_outline import multiscale

        for image in (self.im, 255 - self.im):
            regions = list(multiscale([image]))
            self.assertEqual(len(regions), 1)
            im, m = regions[0]
            self.assertGreater(im[m > 0].mean(), im[m == 0].mean())

    def test_fragment_color_guards(self):
        from normal_parts.shared_outline_color import FragmentColor

        self.assertIsNone(FragmentColor.learn([self.im] * 40))
        c = FragmentColor()
        for value in (True, False):
            m = np.full(self.im.shape[:2], value)
            self.assertIs(c.refine(self.im, m), m)

    def test_fragment_growth(self):
        from normal_parts.shared_outline_color import FragmentColor

        c = FragmentColor()
        c.low = 300
        c.typ = 500
        c.width = 21
        c.vec = np.array([-1, 0, 1], "f")
        c.limit = 15
        c.peak = 40
        im = self.im.copy()
        im[90:110, 90:110] = [0, 0, 100]
        m = np.zeros(im.shape[:2], bool)
        m[95:105, 95:105] = True
        a = c.refine(im, m)
        self.assertTrue(a[m].all())
        self.assertGreater(a.sum(), m.sum())
        self.assertIs(c.refine(self.im, m), m)
