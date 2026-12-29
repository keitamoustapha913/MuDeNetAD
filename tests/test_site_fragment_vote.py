import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts import site_fragment_vote as vote


class FragmentTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 80, 3), "B")
        cv.circle(self.image, (40, 40), 14, (210, 210, 210), 4)
        self.model = SimpleNamespace(
            population=SimpleNamespace(radius=6, count=1, cutoff=1.0),
            boundary=np.ones((80, 80), bool),
            pattern=np.ones((33, 33)),
        )

    def test_find_unranked_center_only_inside_enclosure(self):
        centers = vote.openings(self.image, self.model)
        self.assertIn([40, 40], centers[:, 1:].tolist())
        self.model.boundary[:] = False
        self.assertEqual(len(vote.openings(self.image, self.model)), 0)

    def test_learned_kernel_ignores_explained_center(self):
        kernel = vote.learn_kernel([self.image], [[[1, 40, 40]]], 1, 33)
        value, point = vote.peak(self.image, kernel, [], self.model.boundary)
        np.testing.assert_array_equal(point, [40, 40])
        value2, _ = vote.peak(self.image, kernel, [point], self.model.boundary)
        self.assertLess(value2, value)

    def test_require_both_scores_at_same_center(self):
        data = (
            np.array([[10, 10], [60, 60]]),
            np.ones((2, 80, 128)),
            np.array([10, 25]),
            np.array([4.0, 1.0]),
        )
        with patch.object(vote, "sizes", return_value=data):
            net, radius, both = vote.larger(self.image, self.model, None, [15, 2])
            self.assertTrue(net.any() and radius.any())
            self.assertIsNone(both)
            data[-1][1] = 3
            _, _, both = vote.larger(self.image, self.model, None, [15, 2])
            np.testing.assert_array_equal(radius, both)

    def test_no_evidence_without_calibration(self):
        with patch.object(vote, "sizes", return_value=None):
            limits = vote.size_limits([self.image], self.model, None)
            self.assertTrue(np.isinf(limits).all())

    def test_endpoint_midpoint_must_be_inside(self):
        bare = Mock(limit=1.0, width=6)
        bare.match.return_value = (2.0, np.array([[20, 40], [60, 40]]))
        span = SimpleNamespace(dense=[None, None, None, 4])
        boundary = self.model.boundary
        self.assertTrue(vote.endpoint_mask(bare, span, boundary, self.image).any())
        boundary[40, 40] = False
        self.assertIsNone(vote.endpoint_mask(bare, span, boundary, self.image))

    def test_fallback_preserves_all_records(self):
        row = (False, True, 10, 5, 4)
        result = vote.compare(
            self.model,
            ([self.image],) * 3,
            [(np.ones((1, 2, 3)),)] * 3,
            [row],
            [self.model.boundary],
            None,
            None,
            None,
            None,
            None,
        )
        self.assertEqual(set(result), set(vote.METHODS))
        self.assertTrue(all(v == [row] for v in result.values()))
