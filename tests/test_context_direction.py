import unittest

import numpy as np
import torch

from context_cells import restore
from context_direction import fit, orient


class DirectionTest(unittest.TestCase):
    def test_flip_keeps_projection(self):
        tiles = np.zeros((2, 9, 9, 3), np.uint8)
        tiles[0, 4, 3, 1] = 255
        tiles[1] = tiles[0, :, ::-1]
        sites = [(0, (0, 0, 9, 9), np.eye(2, 3))] * 2
        updated, posed, count = orient(
            lambda x: x[:, :, -2].sum(1), tiles, sites, (None, None, slice(6, 9))
        )
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(updated[0], updated[1])
        for i, (_, cell, mat) in enumerate(posed):
            result = restore((9, 9), cell, mat, updated[i, :, :, 1] > 0)
            np.testing.assert_array_equal(result, tiles[i, :, :, 1] > 0)
        np.testing.assert_array_equal(sites[0][-1], np.eye(2, 3))

    def test_repeat(self):
        x = torch.rand(20, 7, 7)
        state = torch.get_rng_state()
        torch.testing.assert_close(fit(x, 7, steps=2)(x), fit(x, 7, steps=2)(x))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_projection(self):
        from context_curve import match, shapes

        mask = np.zeros((23, 23), bool)
        mask[10:13, 12:22] = True
        region = mask, slice(10, 13), slice(12, 22)
        rows = slice(1, 22)
        straight, changed = shapes(region, rows)
        observed, joined = match(changed[::15], region, rows)
        self.assertTrue((observed <= joined).all())
        self.assertTrue(((straight > 0) <= joined).all())
        self.assertTrue((observed.sum((1, 2)) > 0).all())

    def test_agreement(self):
        from unittest.mock import Mock

        from context_direction_review import DirectionReview

        model = DirectionReview.__new__(DirectionReview)
        model.models = {42: None, 7: None}
        a = np.eye(2, dtype=bool)
        b = ~a
        model.candidates = Mock(return_value={42: [None, b], 7: [a, None]})
        self.assertFalse(model.predict(None, a.shape, 42).any())
        model.candidates.return_value = {42: [a, b], 7: [b, a]}
        np.testing.assert_array_equal(model.predict(None, a.shape, 42), a)
        np.testing.assert_array_equal(model.predict(None, a.shape, 7), b)
        with self.assertRaises(ValueError):
            DirectionReview(None, None, (7, 7))

    def test_no_visible_components(self):
        from context_direction_review import DirectionReview

        model = DirectionReview.__new__(DirectionReview)
        model.models = {42: None, 7: None}
        model.layout = ([np.array([6, 26, 46]), np.array([6, 26, 46])], 90)
        result = model.predict(np.zeros((52, 52, 3), np.uint8), (104, 104), 42)
        self.assertEqual(result.shape, (104, 104))
        self.assertFalse(result.any())
