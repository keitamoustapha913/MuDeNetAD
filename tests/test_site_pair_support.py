import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_pair_support as pairs


class PairSupportTests(unittest.TestCase):
    def setUp(self):
        self.segments = np.array([[[12, 20], [60, 20]], [[10, 60], [90, 60]]])
        self.centers = np.array([[90, 60], [12, 20]])
        self.image = np.zeros((100, 120, 3), "B")

    def test_assignment_handles_reversal_and_order(self):
        for segments in (self.segments, self.segments[::-1], self.segments[:, ::-1]):
            self.assertTrue(pairs.separate(segments, self.centers, 5))

    def test_each_segment_needs_a_different_anchor(self):
        self.assertFalse(
            pairs.separate(self.segments, np.array([[12, 20], [60, 20]]), 5)
        )
        self.assertFalse(pairs.separate(self.segments[[0, 0]], self.centers, 5))

    def test_missing_contour_does_not_confirm(self):
        template = np.ones((2, 49, 106), "f")
        self.assertIsNone(pairs.match(self.image, template, [48, 80], 8))

    def test_texture_inside_a_part_does_not_count_as_extra(self):
        support = np.ones(self.image.shape[:2], bool)

        def remaining():
            return pairs.residual(
                self.image, np.empty((0, 3)), self.segments, support, 10, 8
            )

        self.image[20:23, 20:50:2] = 255
        self.assertEqual(remaining(), 0)
        self.image[80:90, 85:105:2] = 255
        self.assertGreater(remaining(), 0)

    def test_validation_controls_both_match_quality_and_residual(self):
        val = np.stack([self.image] * 4)
        points = np.array([[50.0, 40.0, 0.9], [110.0, 65.0, 0.4]])
        result = ([np.stack([points] * n) for n in (4, 4, 1)], 0.5, 5, None, None)
        grids = np.zeros((2, 49, 106, 2))
        grids[:, 24, 5] = self.centers
        record = (np.array([3.0, 2.0, 1.0]), None, grids)
        normal = (self.segments, np.array([[0.7, 100], [0.8, 130]]))
        with (
            patch.object(
                pairs.site_span_review,
                "aligned",
                return_value=np.zeros((4, 2, 49, 106)),
            ),
            patch.object(pairs, "match", return_value=normal) as match,
            patch.object(pairs, "residual", return_value=8) as residue,
        ):

            def fit():
                return pairs.fit(
                    val,
                    np.stack([self.segments] * 4),
                    (None, None, None, 8),
                    val,
                    [record] * 4,
                    result,
                )

            check = fit()
            self.assertTrue(check(0, self.image, record))
            residue.return_value = 9
            self.assertFalse(check(0, self.image, record))
            residue.return_value = 8
            match.return_value = (self.segments, np.array([[0.9, 42], [0.8, 130]]))
            self.assertFalse(check(0, self.image, record))
            match.return_value = normal
            self.assertFalse(check(0, self.image, ([3, 2, 1.5], None, grids)))
            result[0][2][0, -1, 2] = 0.75
            self.assertFalse(check(0, self.image, record))
            match.return_value = None
            self.assertIsNone(fit())
