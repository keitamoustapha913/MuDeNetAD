import unittest

import numpy as np

from peak_counterpart import distances, responses


class CounterpartTest(unittest.TestCase):
    def test_self_and_partial_overlaps_are_excluded(self):
        image = np.zeros((24, 24, 3), "f")
        image[:9, :9] = 1
        bank = np.zeros((2, *image.shape), "f")
        self.assertEqual(distances(image, bank, 0, 0), (1, 1))
        bank[1] = image
        self.assertEqual(distances(image, bank, 0, 0), (1, 0))
        image[-9:, -9:] = 1
        elsewhere, reference = distances(image, bank, 23, 23)
        self.assertAlmostEqual(elsewhere, 0, places=3)
        self.assertEqual(reference, 1)

    def test_each_patch_uses_its_own_nearest_normal(self):
        image = np.random.default_rng(42).random((20, 20, 3), dtype=np.float32)
        bank = np.zeros((2, *image.shape), "f")
        bank[0, :9, :9] = image[:9, :9]
        bank[1, -9:, -9:] = image[-9:, -9:]
        idx = np.array([0, 19])
        scores = responses(image, bank, np.ones((20, 20)), idx, idx)
        np.testing.assert_array_equal(scores["joint"], [0, 0])
        np.testing.assert_array_equal(scores["reference"], [0, 0])
        self.assertTrue((scores["peer"] > 0).all())

    def test_rejects_trivial_geometry(self):
        im = np.zeros((12, 12, 3), "f")
        with self.assertRaises(ValueError):
            distances(im, im[None], 4, 4)
