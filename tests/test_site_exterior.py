import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_exterior as ex


class ExteriorTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((128, 160, 3), "B")
        self.im[15:-15, 15:-15] = 120
        self.depth = ex.depthmap(self.im)
        self.score = np.where(self.depth > 0, -5.0, 5.0)
        self.score[52:72, 65:85] = 6.0

    def test_learns_from_unmarked_frame_and_preserves_rng(self):
        before = torch.random.get_rng_state()
        model = ex.learn_background([self.im], 7, 5)
        score, depth = ex.signal(self.im, model)
        self.assertGreater(score[3, 3], 0)
        self.assertLess(score[60, 70], 0)
        np.testing.assert_array_equal(depth, self.depth)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_rejects_weak_interior_and_leaves_exterior_unmarked(self):
        w, l = ex.candidates(self.score, self.depth, 5)
        self.assertEqual(w.max(), 400)
        self.assertFalse(w[l][self.depth == 0].any())
        self.score[52:72, 65:85] = 1
        self.assertFalse(ex.candidates(self.score, self.depth, 5)[0].any())

    def test_missing_frame_or_inventory(self):
        self.assertIsNone(ex.Exterior.learn(None, [self.im], [self.im], 7))
        self.assertIsNone(ex.learn_background([self.im * 0], 7, 5))
        prior = self.depth > 0
        model = ex.Exterior((None, None, None), 5, 25)
        self.assertIs(model.options(self.im * 0, prior)[-1], prior)

    def test_calibration_and_merge(self):
        prior = np.zeros(self.depth.shape, bool)
        prior[30, 30] = True
        model = ex.Exterior((), 5, 400)
        with patch.object(ex, "signal", return_value=(self.score, self.depth)):
            self.assertIs(model.options(self.im, prior)[-1], prior)
            model.limit = 399
            (union,) = model.options(self.im, prior)
            self.assertEqual(union.sum(), 401)
            self.assertTrue(union[30, 30])
            self.assertTrue(union[60, 70])
