import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts.site_arc_search import ArcSearch, peak


class ArcSearchTest(unittest.TestCase):
    def test_vote_for_incomplete_ring_and_exclude_known_parts(self):
        image = np.zeros((100, 120, 3), np.uint8)
        center = np.array([57, 43])
        cv.ellipse(image, tuple(center), (18, 18), 0, 35, 320, (255, 255, 255), 6)
        region = np.ones(image.shape[:2], bool)
        score, point = peak(image, (15, 22), [], region)
        self.assertLess(np.linalg.norm(point - center), 2)
        self.assertGreater(score, 0)
        self.assertLess(peak(image, (15, 22), [center], region)[0], score)
        self.assertEqual(peak(image, (15, 22), [], ~region)[0], 0)

    @patch("normal_parts.site_arc_search.evidence")
    @patch("normal_parts.site_arc_search.candidates")
    def test_require_missing_candidate_and_excess_joint_evidence(
        self, candidates, evidence
    ):
        m = SimpleNamespace(
            population=SimpleNamespace(count=1, cutoff=0.0), pattern=np.empty((18, 18))
        )
        arc = SimpleNamespace(radii=(5, 8))
        prior = np.ones((50, 50), bool)
        rows = np.array([[[1.0, 25.0, 25.0]]])
        candidates.return_value = (rows, None)
        check = ArcSearch(2.0)
        self.assertIs(check.predict(m, arc, None, prior), prior)
        evidence.assert_not_called()
        rows[0, 0, 0] = -1.0
        evidence.return_value = (2.0, np.array([25, 25]), np.ones(128))
        self.assertIs(check.predict(m, arc, None, prior), prior)
        evidence.return_value = (3.0, np.array([25, 25]), np.ones(128))
        mask = check.predict(m, arc, None, prior)
        self.assertTrue(mask[25, 31])
        self.assertFalse(mask[25, 25])
