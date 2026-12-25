import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.compatibility import Compatibility
from normal_parts.landmark_pair import LandmarkPair, Observation, ViewNet, bins, frame


class PairTests(unittest.TestCase):
    def setUp(self):
        self.model = LandmarkPair()
        self.model.relation = Compatibility(
            {(i, j): np.arange(2) for i in range(3) for j in range(3) if i != j}, 3
        )
        self.model.continuity = None
        self.model.heights = np.array([14, 30])
        self.model.bias = 0
        self.model.weights = np.array([1.0])
        self.model.origin = np.zeros(1)
        self.model.limit = 3
        self.model.gap_limit = 40
        self.model.r = 10
        self.model.density = 4
        self.model.net = Mock()
        self.model.net.classify.return_value = np.array([0, 0])
        self.mask = np.zeros((80, 120), "uint8")
        self.p = np.array([[20.0, 40.0], [100.0, 40.0]])
        middle = np.zeros((80, 60), int)
        middle[38:42] = 1
        self.obs = Observation(
            self.p, np.ones((2, 2)), middle, 30, np.zeros(2), np.zeros(1)
        )
        self.model.observe = Mock(return_value=self.obs)

    def test_partial_absence_never_implies_global_contraction(self):
        self.assertIsNone(self.model.score(None, self.p[:1], self.mask))
        self.assertFalse(self.mask.any())
        self.model.observe.assert_not_called()

    def test_global_violations_require_zero_or_two_points(self):
        for p, event in [
            (self.p[:0], "absent_layout"),
            (self.p * 0.3, "contracted_layout"),
        ]:
            self.mask.fill(0)
            self.assertEqual(self.model.score(None, p, self.mask), event)
            self.assertTrue(self.mask.all())

    def test_missing_and_extra_material(self):
        self.obs.middle.fill(0)
        self.assertEqual(self.model.score(None, self.p, self.mask), "missing_middle")
        self.assertTrue(self.mask[40, 50])
        self.assertFalse(self.mask[40, 5])
        self.mask.fill(0)
        self.obs.middle[20:28] = 1
        self.assertEqual(self.model.score(None, self.p, self.mask), "surplus_middle")
        self.assertTrue(self.mask[23, 55])
        self.assertFalse(self.mask[40, 55])

    def test_variant_mask_excludes_common_interior(self):
        self.obs.middle *= 2
        self.assertEqual(
            self.model.score(None, self.p, self.mask), "variant_disagreement"
        )
        self.assertTrue(self.mask[40, 60] and self.mask[50, 20])
        self.assertFalse(self.mask[40, 20])

    def test_observed_pose_can_explain_a_shift(self):
        self.obs.offsets[0] = 10
        self.assertEqual(self.model.score(None, self.p, self.mask), "relative_position")
        self.obs.contours[0] = 10
        self.assertIsNone(self.model.score(None, self.p, self.mask))

    def test_coordinate_frame(self):
        for pts in [np.array([[12, 15], [12, 75]]), np.array([[80, 50], [12, 20]])]:
            matrix, size = frame((100, 100), pts)
            self.assertGreaterEqual(min(size), 100)
            xy = pts @ matrix[:, :2].T + matrix[:, 2]
            self.assertAlmostEqual(*xy[:, 1])
            self.assertAlmostEqual(
                abs(xy[0, 0] - xy[1, 0]), np.linalg.norm(pts[0] - pts[1])
            )

    def test_color_bins_do_not_overflow(self):
        np.testing.assert_array_equal(
            bins(np.array([[255, 255, 255], [0, 0, 0]], "uint8")), [511, 0]
        )

    def test_inapplicable_layout_abstains(self):
        inv = Mock(fixed=True)
        inv.model.count = 3
        self.assertIsNone(LandmarkPair.learn(inv, [], [], 42))
        inv.model.count = 2
        with patch(
            "normal_parts.landmark_pair.appearance_modes", return_value=np.zeros(20)
        ):
            self.assertIsNone(LandmarkPair.learn(inv, [], [], 42))

    def test_classify_one_endpoint_without_context(self):
        torch.set_num_threads(1)
        labels = np.tile(np.arange(3), 12)
        x = np.stack([labels * 10, labels * 100], 1)
        net = ViewNet.fit(x, labels, 42)
        np.testing.assert_array_equal(net.classify(x[:3] + 1), labels[:3])
