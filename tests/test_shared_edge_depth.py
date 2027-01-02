import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_edge_depth as depth


class EdgeDepthTests(unittest.TestCase):
    def test_uniform_images_have_finite_features_and_no_edits(self):
        for value in (0.0, 1.0):
            c = np.full((24, 32, 2), value, "f")
            x = depth.features(c)
            self.assertEqual(x.shape, (24, 32, 15))
            self.assertTrue(np.isfinite(x).all())
            self.assertIsNone(depth.train([c], 42))

    def test_estimates_follow_image_orientation(self):
        c = np.zeros((48, 64, 2), "f")
        c[10:32, 12:38] = 1.7
        c[16:21, 38:44] = 1.8
        x = depth.features(c)
        self.assertGreater(x[18, 42, -2], x[18, 23, -2])
        np.testing.assert_allclose(
            depth.features(np.flip(c, 1)), np.flip(x, 1), atol=1e-5
        )

    def test_review_uses_separate_components(self):
        c = np.zeros((12, 12, 2), "f")
        c[:4, :4, 1] = 1.5
        field = np.full((12, 12), -1.0, "f")
        field[:4, :4] = 2
        field[9:, 9:] = 7
        check = depth.Check(None, None, lambda row: row[1], 5.0, 1.0, 1.0)
        with patch.object(depth, "response", return_value=field):
            masks = check.predict(c)
        np.testing.assert_array_equal(masks["joint"], field == 2)
        np.testing.assert_array_equal(masks["peak"], field == 7)
        np.testing.assert_array_equal(masks["linear"], field > 0)

    def test_cutoffs_are_strict(self):
        c = np.ones((10, 10, 2), "f")
        check = depth.Check(None, None, lambda row: row[1], 1.0, 1.0, 1.0)
        with patch.object(depth, "response", return_value=c[:, :, 0]):
            self.assertFalse(any(m.any() for m in check.predict(c).values()))
            check.limit = 0
            self.assertFalse(check.predict(c)["joint"].any())

    def test_empty_foreground_disables_color_calibration(self):
        self.assertIsNone(depth.chroma_limit([np.zeros((20, 30, 2), "f")]))
