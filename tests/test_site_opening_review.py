import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_opening_review import OpeningReview, competing_region, evidence


class OpeningReviewTest(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((40, 60), bool)
        self.prior[5:25, 2:15] = True
        self.field = np.zeros(self.prior.shape, "f")
        self.field[20:30, 40:50] = 1
        self.field[5:10, 32:36] = 0.5

    def test_patch_score_is_taken_at_exposure_peak_even_at_partial_cell(self):
        exposure = np.zeros((42, 62), "f")
        exposure[-1, -1] = 2
        context = np.full((8, 12), 9, "f")
        context[-1, -1] = 3
        self.assertEqual(evidence(exposure, context), (6, (41, 61)))

    def test_agreement_requires_same_connected_region(self):
        result = competing_region(self.field, (21, 41), self.prior)
        np.testing.assert_array_equal(result, self.field == 1)
        for point in [(7, 33), (15, 15)]:
            self.assertIs(competing_region(self.field, point, self.prior), self.prior)

    def test_preserve_overlapping_and_smaller_warnings(self):
        for prior in (self.field == 0.5, self.prior.copy()):
            if prior.sum() > 100:
                prior[21, 41] = True
            self.assertIs(competing_region(self.field, (21, 41), prior), prior)

    def test_skip_empty_prior_and_require_strict_improvement(self):
        det = OpeningReview((), (), 5)
        with patch.object(
            det, "measure", return_value=(5, (21, 41), self.field)
        ) as measure:
            blank = np.zeros_like(self.prior)
            self.assertIs(det.predict(None, blank), blank)
            measure.assert_not_called()
            self.assertIs(det.predict(None, self.prior), self.prior)
            det.limit = 4
            np.testing.assert_array_equal(
                det.predict(None, self.prior), self.field == 1
            )
