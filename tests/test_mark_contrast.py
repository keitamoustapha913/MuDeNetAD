import unittest

import numpy as np

from normal_parts.mark_contrast import contrast, proposals


class ContrastTests(unittest.TestCase):
    def test_constant_and_empty_surfaces_have_no_candidates(self):
        image = np.full((80, 80, 3), 100, "B")
        for value in (True, False):
            area = np.full(image.shape[:2], value)
            self.assertEqual(proposals(image, (area, 2, 0)), [])

    def test_both_polarities_and_singular_color_covariance(self):
        area = np.ones((80, 80), bool)
        for value in (35, 215):
            image = np.full((80, 80, 3), 125, "B")
            image[36:45, 36:45] = value
            hits = proposals(image, (area, 2, 0))
            (x, y, _), patch = hits[0]
            self.assertTrue(36 <= x <= 44 and 36 <= y <= 44)
            self.assertEqual(patch.shape, (33, 21, 3))
            self.assertLessEqual(len(hits), 24)

    def test_channel_order_and_area(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (80, 80, 3), dtype="B")
        area = np.indices((80, 80))[0] < 40
        result = contrast(image, area)
        self.assertFalse(result[~area].any())
        np.testing.assert_allclose(result, contrast(image[:, :, ::-1], area), atol=1e-4)
