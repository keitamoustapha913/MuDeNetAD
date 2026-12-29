import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.site_joint_detail import JointDetail, agreement
from normal_parts.site_part_detail import PartDetail


class JointDetailTests(unittest.TestCase):
    def test_disconnected_evidence_cannot_pool_across_regions(self):
        relative = np.zeros((25, 40), np.float32)
        relative[:15, :15] = 1.1
        relative[:15, 20:35] = 1.1
        relative[15:18, :15] = 0.9
        neural = np.full_like(relative, 2)
        neural[0] = 1.5
        self.assertFalse(agreement(relative, neural).any())
        neural[0, :15] = 2
        expected = np.zeros_like(relative, bool)
        expected[:18, :15] = True
        np.testing.assert_array_equal(agreement(relative, neural), expected)

    def test_flat_training_and_validation_abstain(self):
        tile = np.zeros((36, 36, 3), np.uint8)
        fit = JointDetail.learn([tile, tile], [tile, tile])
        self.assertTrue(np.isfinite(fit.precision).all())
        self.assertFalse(fit.predict(tile + 100, np.full((36, 36), 3)).any())

    def test_validation_controls_limit(self):
        tile = np.zeros((36, 36, 3), np.uint8)
        fit = JointDetail.learn([tile, tile + 2], [tile + 10, tile + 3])
        neural = np.full((36, 36), 2)
        self.assertAlmostEqual(fit.limit, fit.distance(tile + 10).max())
        self.assertFalse(fit.predict(tile + 3, neural).any())
        self.assertTrue(fit.predict(tile + 20, neural).all())

    def test_joint_overrides_detail_only_with_agreement(self):
        reg, net, joint = Mock(), Mock(), Mock()
        tile = np.zeros((30, 30, 3), np.uint8)
        reg.aligned.return_value = [(2, tile, np.eye(2, 3, dtype="f"))]
        score = np.zeros((30, 30), np.float32)
        score[:5, :5] = 3
        net.score.return_value = score
        model = PartDetail(reg, {2: net}, "joint", 1, {2: joint})
        blank = np.zeros_like(score, bool)
        bridge = Mock(axis=0)
        bridge.orient.return_value = tile
        joint.predict.return_value = blank
        np.testing.assert_array_equal(model.predict(bridge, tile, blank), score > 0)
        joint.predict.return_value = score == 0
        np.testing.assert_array_equal(model.predict(bridge, tile, blank), score == 0)
        self.assertIs(model.predict(bridge, tile, score), score)
