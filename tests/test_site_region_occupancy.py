import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_region_occupancy import Occupancy, fit, largest, offsets


class RegionOccupancyTests(unittest.TestCase):
    def test_offsets_follow_nearest_landmark_and_ignore_camera_shift(self):
        points = np.array([[10.0, 4.0], [24.0, 5.0]])
        xy = np.array([[12, 4], [22, 7]])
        expected = [[1, 0], [-1, 1]]
        np.testing.assert_array_equal(offsets(xy, points, 2), expected)
        np.testing.assert_array_equal(offsets(xy + 7, points + 7, 2), expected)

    def test_largest_connected_patch_excludes_background(self):
        roi = np.ones((5, 8), bool)
        roi[:, 3:5] = False
        visible = np.zeros_like(roi)
        visible[1:3, :2] = True
        visible[3:5, 6] = True
        n, mask = largest(roi, visible[roi])
        self.assertEqual(n, 4)
        self.assertTrue(mask[1:3, :2].all())
        self.assertFalse(mask[:, 3:].any())
        self.assertEqual(largest(roi, np.zeros(roi.sum(), bool))[0], 0)

    def test_fit_recovers_asymmetric_membership_and_preserves_rng(self):
        xy = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], "f")
        truth = np.array([True, False, True, False])
        state = torch.random.get_rng_state()
        net = fit(xy, truth, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        with torch.no_grad():
            np.testing.assert_array_equal(
                net(torch.from_numpy(xy)).flatten().numpy() > 0, truth
            )

    def test_require_complete_region_and_enough_landmarks(self):
        prior = np.ones((20, 20), bool)
        obj = Occupancy(None, None, 0, Mock(), None)
        obj.extension.proposal.return_value = None
        crowd = SimpleNamespace(part=prior, limit=1, detector=Mock())
        crowd.detector.locate.return_value = ([5], [5], [2])
        mix = SimpleNamespace(crowd=crowd, layouts=np.zeros((1, 2, 2)))
        local = prior.copy()
        local[0, 0] = False
        self.assertIs(obj.predict(mix, None, local), local)
        obj.extension.proposal.assert_not_called()
        self.assertIs(obj.predict(mix, None, prior), prior)
