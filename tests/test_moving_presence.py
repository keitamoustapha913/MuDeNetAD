import unittest

import numpy as np

from moving_patches import bands
from moving_presence import Inventory, suppress


class PresenceTest(unittest.TestCase):
    def test_strongest_first_does_not_remove_distant_neighbor(self):
        points = np.array([[[0, 0], [3, 0], [6, 0], [10, 0]]])
        scores = np.array([[5.0, 4.0, 3.0, 1.0]])
        result = suppress(points, scores, 4)
        np.testing.assert_array_equal(result, [[5, -np.inf, 3, 1]])
        np.testing.assert_array_equal(scores, [[5, 4, 3, 1]])

    def test_ambiguity_disables_inventory(self):
        x = np.ones((12, 4, 16), dtype="f")
        xy = np.zeros((12, 4, 2))
        self.assertIsNone(Inventory.learn(x, x, 7, xy, 0))
        self.assertIsNone(Inventory.learn(x, x, 7, xy, 1))

    def test_shortage_extra_and_type_exchange(self):
        model = Inventory(
            lambda z: z[:, :, 0],
            lambda z: z[:, :, 1:],
            0,
            2,
            {"count": 1, "match": False},
            0,
        )
        points = np.tile([[4, 4], [10, 4], [16, 4], [22, 4]], (4, 1, 1))
        x = np.zeros((4, 4, 3))
        x[:, :, 0] = [[1, -1, -1, -1], [1, 1, 1, -1], [1, 1, -1, -1], [1, 1, -1, -1]]
        x[:, :, 1] = [[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]]
        region = np.ones((10, 26), bool)
        reasons, masks = zip(*model.predict(points, x, region, 1))
        self.assertEqual(reasons, ("missing", "extra", "exchange", "normal"))
        self.assertTrue(masks[0].all())
        self.assertFalse(masks[1][4, 10])
        self.assertTrue(masks[1][4, 16])
        self.assertTrue(masks[2][4, 10])
        self.assertFalse(masks[3].any())

    def test_band_features_are_invariant_to_quarter_turn(self):
        image = np.random.default_rng(42).integers(0, 255, (41, 41, 3), dtype="B")
        a = bands(image, [[20, 20]], 20)
        b = bands(np.rot90(image).copy(), [[20, 20]], 20)
        np.testing.assert_allclose(a, b, rtol=1e-6)
