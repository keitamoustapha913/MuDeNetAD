import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_arc_gap import ArcGap, contrast_drop, outline, polar


class ArcGapTest(unittest.TestCase):
    def test_polar_sampling_and_reprojection_wrap_at_zero(self):
        image = np.zeros((80, 80, 3), np.uint8)
        image[40, 60] = 255
        data = polar(image, np.array([[40.0, 40.0]]), 54)
        self.assertEqual(data.shape, (1, 128, 27))
        self.assertEqual(data[0, 0, 20], 255)
        scores = np.full(128, -10.0)
        scores[[-1, 0, 1]] = 5.0
        mask = outline(image.shape[:2], (40.0, 40.0), scores, (15, 22))
        self.assertTrue(mask[39:42, 60].all())
        self.assertFalse(mask[40, 40] or mask[40, 20] or mask[40, 65])

    def test_contrast_uses_both_sides(self):
        data = np.ones((1, 1, 128, 27), "f") * 200
        data[:, :, 0:3] = 25
        self.assertEqual(contrast_drop(data)[0, 0, 1], 175)
        data[:, :, :64] = 25
        self.assertEqual(contrast_drop(data)[0, 0, 1], 0)

    def test_flat_and_filled_centers_abstain(self):
        data = np.ones((1, 1, 128, 27), "f")
        for side in (27, 12):
            data[:, :, :, side:] = 0
            self.assertIsNone(ArcGap.fit(data, np.ones((1, 1, 3)), data, 0.0, 42))

    @patch("normal_parts.site_arc_gap.measures")
    @patch("normal_parts.site_arc_gap.collect")
    def test_only_confirmed_parts_may_replace_broad_warning(self, collect, measures):
        compact = SimpleNamespace(
            pattern=np.zeros((24, 24)), population=SimpleNamespace(count=1, cutoff=1.0)
        )
        review = ArcGap(None, (5, 8), np.ones(3))
        prior = np.zeros((50, 50), bool)
        self.assertIs(review.predict(compact, None, prior), prior)
        collect.assert_not_called()
        rows = np.array([[[0.0, 20.0, 20.0]]])
        collect.return_value = (rows, None)
        measures.return_value = (np.ones((1, 1, 128)), np.full((1, 1, 3), 2.0))
        prior[:] = True
        self.assertIs(review.predict(compact, None, prior), prior)
        rows[0, 0, 0] = 2.0
        self.assertTrue(review.predict(compact, None, prior)[20, 26])
        self.assertFalse(review.predict(compact, None, prior)[20, 20])
