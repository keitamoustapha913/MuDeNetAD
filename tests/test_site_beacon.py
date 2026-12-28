import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_beacon as beacon
from normal_parts.peak_set import Population, gradient, scan, vote_field
from normal_parts.site_beacon_check import measurements


class BeaconTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((80, 80, 3), "B")
        cv.circle(self.im, (35, 35), 2, (255, 255, 255), -1)
        self.points = np.array([[[35.0, 35.0]]])

    def test_training_targets_follow_random_crops(self):
        images, targets = beacon.crops([self.im], self.points, 4, 42, 50)
        count = 0
        for x, y in zip(images, targets, strict=True):
            if y.max() < 0.85:
                continue
            yy, xx = np.indices(x.shape)
            center = np.array([(xx * x).sum(), (yy * x).sum()]) / x.sum()
            self.assertLess(np.linalg.norm(center - np.array(cv.minMaxLoc(y)[3])), 1.2)
            count += 1
        self.assertGreater(count, 20)

    def test_weighted_center_and_coordinate_conversion(self):
        field = np.zeros((32, 32), "f")
        field[9, 5:7] = 1
        field[20, 24] = 1
        field[2, 2] = 0.2
        points = beacon.centers(field, [[10, 18], [49, 40]], 8)
        np.testing.assert_allclose(points, [[11.5, 18.5], [48.5, 40.5]])

    def test_empty_response_preserves_proposals(self):
        np.testing.assert_array_equal(
            beacon.centers(np.zeros((40, 40)), self.points[0], 4), self.points[0]
        )

    def test_dense_search_respects_count_and_input(self):
        m = np.zeros((40, 40), "f")
        m[5, 5] = 1
        m[19, 21] = 0.8
        before = m.copy()
        np.testing.assert_allclose(
            beacon.search(m, 4, 2), [[5, 5], [21, 19]], atol=1e-5
        )
        np.testing.assert_array_equal(m, before)

    def test_scan_matches_unsuppressed_peak(self):
        g = gradient(self.im)
        _, strength, _, (x, y) = cv.minMaxLoc(vote_field(g, 4))
        np.testing.assert_array_equal(
            scan(g, 4, 1)[0], [strength, 2 * x + 0.5, 2 * y + 0.5]
        )

    def test_joint_fit_preserves_rng_and_rank(self):
        state = torch.get_rng_state()
        sets = [beacon.crops([self.im], self.points, r, 7, 10) for r in (4, 8)]
        net = beacon.fit(sets, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        pts = beacon.locate(net, [self.im], Population(4, 2, 0, 0))
        self.assertEqual(pts.shape, (1, 2, 2))
        self.assertTrue(np.isfinite(pts).all())

    def test_camera_metric_matches_permuted_positions(self):
        pts = np.array([[[20.0, 20.0], [60.0, 60.0]]])
        mat = np.array([[[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]]])
        self.assertEqual(
            measurements(pts, pts[:, ::-1] + [5, -3], mat, 4), [0, 0, 0, 0]
        )
