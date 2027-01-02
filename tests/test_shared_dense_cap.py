import unittest

import numpy as np
import torch

from normal_parts import shared_dense_cap as model


class CapTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((4, 49, 161, 3), "B")
        self.x[:, 18:30, 60:101] = [10, 180, 200]
        self.x[:, 14:34, 59:64] = [10, 180, 200]
        self.x[:, 10:38, 98:103] = [10, 180, 200]

    def test_end_estimates_follow_displaced_shape(self):
        self.assertEqual(model.ends(self.x), (59, 98))
        self.assertEqual(model.ends(np.roll(self.x, 3, axis=2)), (62, 101))

    def test_no_signal_rejected(self):
        with self.assertRaises(ValueError):
            model.ends(np.zeros_like(self.x))

    def test_width_ratio_tracks_missing_end(self):
        left, _ = model.ends(self.x)
        self.x[0, :, 59:64] = 0
        ratio = model.ratio(self.x, left)
        self.assertLess(ratio[0], ratio[1])
        self.assertAlmostEqual(ratio[1], 20 / 12)

    def test_prototypes_face_the_same_side(self):
        thin, broad = model.outlines(self.x, model.ends(self.x))
        self.assertTrue(thin.any() and broad.any())
        self.assertLess(np.where(thin)[1].max(), 80)
        self.assertLess(np.where(broad)[1].max(), 80)
        self.assertGreater(broad.sum(), thin.sum())

    def test_preserve_unrelated_warnings(self):
        a = np.eye(2, 3, dtype="f")
        old = np.zeros((49, 161), bool)
        old[23, 110:130] = True
        outline = np.zeros_like(old)
        outline[24, 55:64] = True
        np.testing.assert_array_equal(model.review(old, a, outline, 98, False), old)
        np.testing.assert_array_equal(model.review(old, a, outline, 98, True), outline)
        np.testing.assert_array_equal(model.review(old, a, outline, 140, True), old)
        np.testing.assert_array_equal(
            model.review(old & False, a, outline, 98, False), outline
        )

    def test_pigment_requires_compact_high_contrast(self):
        im = np.zeros((40, 40, 3), "B")
        im[10:20, 10:20, 2] = 4
        ref = np.zeros((1, 64**3), "f")
        ref[0, 1] = 9
        self.assertIsNone(model.pigment(im, ref, 2, 400))
        self.assertIsNone(model.pigment(im, ref, 1, 10))
        self.assertTrue(model.pigment(im, ref, 1, 400)[15, 15])

    def test_scores_and_random_state(self):
        state = torch.get_rng_state()
        net = model.fit(self.x, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(net.training)
        self.assertEqual(model.scores(net, self.x).shape, (4, 2))
