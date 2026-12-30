import unittest

import numpy as np

from normal_parts.grid_residual import color_model, contrast, grow, predict, solidity
from normal_parts.grid_residual_results import extend


class GridResidual(unittest.TestCase):
    color = (np.arange(3), np.array([100, 170]))

    def test_channel_order(self):
        im = np.full((3, 4, 3), [185, 15, 115], "B")
        model = color_model(im[None], np.ones(im.shape[:2], bool))
        np.testing.assert_array_equal(model[0], [1, 2, 0])
        np.testing.assert_allclose(contrast(im, model), 1)
        self.assertTrue((contrast(im[:, :, [1, 0, 2]], model) < 0).all())

    def test_shape(self):
        mask = np.zeros((20, 20), bool)
        self.assertEqual(solidity(mask), 0)
        mask[3:17, 5:14] = True
        self.assertEqual(solidity(mask), 1)
        mask[6:14, 8:] = False
        self.assertLess(solidity(mask), 0.8)

    def test_connected_growth_excludes_match(self):
        crop = np.full((7, 11, 3), [20, 70, 95], "B")
        seed = np.zeros((7, 11), bool)
        seed[2, 2] = True
        free = np.ones_like(seed)
        free[:, 5] = False
        result = grow(crop, seed, free, self.color)
        self.assertTrue(result[:, :5].all())
        self.assertFalse(result[:, 5:].any())

    def test_empty_grid(self):
        xy = [np.array([8, 45, 82])] * 2
        self.assertIsNone(
            predict(np.zeros((90, 90, 3), "B"), xy, [], 150, 0.7, self.color)
        )

    def test_replay(self):
        base = {"k": (10, [[5, 18]])}
        rec = {
            "order": [0, 1, 2],
            "scale": [100, 170],
            "area": 150,
            "limit": 0.7,
            "images": {"k": [0.9, 10, [[5, 9], [7, 10]]]},
        }
        self.assertEqual(extend(base, rec)["k"][1][-1], [7, 10])
        self.assertEqual(extend(base, None)["k"][1][-1], [5, 18])
        for i, v in enumerate([0.7, 12, [[0, 5], [9, 7]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
