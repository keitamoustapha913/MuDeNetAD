import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_arc_review import review, target


class ArcReviewTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((80, 80), bool)
        self.mask[35:45, 39:51] = True
        self.points = np.array([[5, 5], [40, 40]])
        self.radii = (15, 22)

    def test_select_leaking_outline_near_candidate(self):
        center, band = target(self.mask, self.points, self.radii)
        np.testing.assert_array_equal(center, self.points[1])
        np.testing.assert_allclose(band, [12, 24.2])
        self.assertIsNone(target(self.mask, self.points[:1], self.radii))
        self.assertIsNone(target(self.mask, [], self.radii))

    def test_do_not_move_existing_arc_or_wide_proposal(self):
        arc = np.zeros_like(self.mask)
        arc[39:41, 54:61] = True
        self.assertIsNone(target(arc, self.points, self.radii))
        arc[40, :] = True
        self.assertIsNone(target(arc, self.points, self.radii))

    @patch("normal_parts.site_arc_review.measures")
    @patch("normal_parts.site_arc_review.candidates")
    def test_each_gate_uses_its_own_validation_limit(self, candidates, measures):
        model = Mock(pattern=np.zeros((55, 55)))
        model.population.count = 2
        arc = Mock(radii=self.radii, limits=np.array([1.0, 2.0, 3.0]))
        image = np.zeros((*self.mask.shape, 3), np.uint8)
        candidates.return_value = (np.array([[[1, 5, 5], [2, 40, 40]]]), None)
        logits = np.full((1, 1, 128), -10.0)
        logits[0, 0, :10] = 2
        measures.return_value = (logits, np.array([[[2.0, 2.0, 1.0]]]))
        for mode in ("direct", "joint"):
            self.assertIs(review(model, arc, image, self.mask, mode), self.mask)
        out = review(model, arc, image, self.mask, "neural")
        self.assertFalse(out[40, 40])
        self.assertTrue(out[40, 55])
        logits.fill(-10)
        self.assertIs(review(model, arc, image, self.mask, "neural"), self.mask)

    def test_ignore_absent_and_large_warnings(self):
        for value in (True, False):
            mask = np.full_like(self.mask, value)
            self.assertIs(
                review(None, Mock(radii=self.radii), None, mask, "neural"), mask
            )
