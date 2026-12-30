import unittest

import numpy as np

from normal_parts import site_profile_photos as photos


class PhotoRemovalTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((40, 60, 3), 200, "B")
        self.bg = np.full_like(self.image, 15)
        self.segment = np.array([[8, 10], [50, 10]], float)

    def test_partial_removals_retain_opposite_ends(self):
        tip, head, full = photos.edits(self.image, self.bg, self.segment, 3)
        self.assertEqual(tip[10, 8, 0], 200)
        self.assertEqual(tip[10, 50, 0], 15)
        self.assertEqual(head[10, 50, 0], 200)
        self.assertEqual(head[10, 8, 0], 15)
        np.testing.assert_array_equal(np.minimum(head, tip), full)
        np.testing.assert_array_equal(self.image, 200)
        np.testing.assert_array_equal(self.bg, 15)

    def test_recomputes_both_channels_after_each_edit(self):
        pair = np.stack([self.segment, self.segment + [0, 20]])[None]
        calls = []

        def extract(image):
            calls.append(image)
            return image[:, :, 0].astype("f")

        out = photos.samples(
            [self.image], [None], pair, self.bg, 3, extract, lambda im, p: extract(im)
        )
        self.assertEqual(out.shape, (3, 2, 144))
        self.assertEqual(len(calls), 12)
        for a, b in zip(calls[::2], calls[1::2], strict=True):
            self.assertIs(a, b)
        self.assertTrue((out[-1].sum(1) < out[0].sum(1)).all())
        np.testing.assert_array_equal(out[:, :, :72], out[:, :, 72:])

    def test_independent_gains_retain_spatial_proportions(self):
        x = np.array([[1, 2, 1, 2], [0, 2, 0, 2]], "f")
        out = photos.augment(x, np.random.default_rng(42))
        np.testing.assert_array_equal(out[:2], x)
        self.assertTrue((out[2:] >= 0.9 * x).all() and (out[2:] <= 1.1 * x).all())
        self.assertNotEqual(out[2, 0], out[2, 2])
        self.assertEqual(out[2, 0] * 2, out[2, 1])
