import unittest

import numpy as np

from normal_parts import shared_extras as extras


class SurplusTest(unittest.TestCase):
    def test_select_whole_overrepresented_group(self):
        labels = np.array([0, 1, 1, 1, 0])
        np.testing.assert_array_equal(extras.surplus(labels, [2, 2]), labels == 1)
        np.testing.assert_array_equal(extras.surplus(labels, [1, 3]), labels == 0)
        self.assertFalse(extras.surplus(labels, [2, 3]).any())

    def test_contrast_polarity_and_transient_noise(self):
        patch = np.full((17, 17), 30, "B")
        patch[3:12, 5:14] = 220
        patch[6:9, 8:11] = 30
        for a in [patch, 255 - patch]:
            median, mask = extras.silhouette([a, a, np.zeros_like(a)])
            np.testing.assert_array_equal(median, a)
            np.testing.assert_array_equal(mask, patch == 220)

    def test_local_alignment(self):
        reference = np.zeros((9, 9), "B")
        reference[1:8, 2:7] = 210
        gray = np.zeros((30, 40), "B")
        gray[7:16, 15:24] = reference
        pt = np.array([16.0, 13.0])
        aligned = extras.place(gray, pt, reference, reference > 0, 4)
        np.testing.assert_array_equal(aligned, gray > 0)
        self.assertFalse(
            np.array_equal(extras.place(gray, pt, reference, reference > 0, 0), aligned)
        )
        self.assertFalse(
            extras.place(gray, np.array([0.0, 0.0]), reference, reference > 0, 0).any()
        )

    def test_native_coordinates(self):
        points, shape = extras.native(
            np.zeros((220, 640, 3), "B"), np.array([[10, 20]]), 9
        )
        np.testing.assert_allclose(points, [[81.5, 20.5]])
        self.assertEqual(shape, (36, 18))
        self.assertIsNone(extras.Extras.learn(None, []))
