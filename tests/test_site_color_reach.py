import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_color_reach import ColorReach, chroma, extend
from normal_parts.site_inventory import Inventory


class ColorReachTest(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((90, 90), bool)
        self.prior[30:60, 30:60] = True
        self.field = np.zeros(self.prior.shape, "f")
        self.field[35:55, 45:75] = 12
        self.field[10:20, 30:40] = 15
        self.image = np.zeros((*self.prior.shape, 3), "B")

    def test_require_strong_evidence_outside_blur_and_limit_reach(self):
        m = extend(self.prior, self.field, 5, 10, 10)
        self.assertTrue(m[42, 68])
        self.assertFalse(m[42, 71])
        self.assertFalse(m[15, 35])
        self.assertTrue(m[self.prior].all())
        self.field[35:55, 62:75] = 8
        self.assertIs(extend(self.prior, self.field, 5, 10, 10), self.prior)

    def test_reject_oversized_and_neutral_regions(self):
        self.assertIs(extend(self.prior, self.field + 15, 5, 10, 30), self.prior)
        model = ColorReach(np.zeros((10, 3)), 10)
        self.assertIs(model.predict(self.image, self.prior), self.prior)

    def test_common_brightness_offset_preserves_projection(self):
        self.image[self.prior] = [10, 40, 120]
        np.testing.assert_allclose(
            chroma(self.image), chroma(self.image + 40), atol=2e-5
        )

    def test_only_unchanged_color_or_edge_warnings(self):
        detector = Inventory(
            Mock(), color_reach=Mock(), color_extent=Mock(), edges=Mock()
        )
        blank = np.zeros_like(self.prior)
        revised = np.roll(self.prior, 1, axis=0)
        detector.color_reach.predict.return_value = revised
        detector.color_extent.predict.side_effect = lambda image, prior: prior
        detector.edges.predict.return_value = self.prior
        with patch.object(detector, "_inventory", return_value=self.prior) as original:
            self.assertIs(detector.predict(self.image), self.prior)
            detector.color_reach.predict.assert_not_called()
            original.return_value = blank
            self.assertIs(detector.predict(self.image), revised)
            detector.color_extent.predict.side_effect = None
            detector.color_extent.predict.return_value = self.prior
            self.assertIs(detector.predict(self.image), revised)
            detector.opening_review = Mock()
            detector.opening_review.predict.return_value = blank
            self.assertIs(detector.predict(self.image), blank)
            self.assertEqual(detector.color_reach.predict.call_count, 2)
