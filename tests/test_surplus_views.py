import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_inventory import SharedInventory
from normal_parts.surplus_views import (
    SurplusViews,
    continuity,
    excess,
    project,
    silhouette,
)


class SurplusTests(unittest.TestCase):
    def test_inventory_supports_arbitrary_counts_and_order(self):
        expected = np.array([2, 1, 1])
        labels = np.array([2, 0, 1, 0, 2])
        for order in (np.arange(5), np.array([2, 0, 4, 1, 3])):
            np.testing.assert_array_equal(
                excess(labels[order], expected), labels[order] == 2
            )
        for types in [[0, 0, 0, 0, 1], [0, 0, 1, 2], [0, 1, 1, 2, 2, 0]]:
            self.assertIsNone(excess(np.array(types), expected))

    def test_template_learned_from_repeated_support(self):
        patches = np.zeros((11, 49, 106), "uint8")
        patches[:, 16:29, 3:61] = 200
        patches[:4, 3:9, 70:90] = 255
        patches[:, 38:43, 80:90] = 180
        mask = silhouette(patches)
        self.assertEqual(int(mask.sum()), 13 * 58)
        self.assertIsNone(silhouette(patches * 0))
        patches[0, :, 23:42] = 0
        score = continuity(patches, (3, 16, 58, 13))
        self.assertEqual(score[0], 0)
        self.assertTrue((score[1:] == 200).all())

    def test_projection_follows_pose(self):
        y, x = np.indices((7, 13))
        grid = np.stack([20 - y, 5 + x], -1)
        mask = project(grid, np.ones((7, 13), "uint8"), (30, 40))
        target = np.zeros_like(mask)
        target[5:18, 14:21] = True
        np.testing.assert_array_equal(mask, target)

    def test_refuse_incomplete_or_stationary_inventory(self):
        self.assertIsNone(SurplusViews.learn(Mock(fixed=True), [], [], 7))
        net = SurplusViews(np.array([1, 1]))
        net.inventory = Mock(threshold=1)
        net.inventory.model.locate.return_value = (None, np.array([4.0, 0.8, 0.5]))
        self.assertIsNone(net.predict(None))

    def test_classifier_preserves_batch_and_proposal_dimensions(self):
        model = SurplusViews(np.array([2, 1, 2]))
        views = np.zeros((4, 6, 49, 106), "uint8")
        kinds, scores = model.classify(views)
        self.assertEqual(kinds.shape, (4, 6))
        self.assertEqual(scores.shape, (4, 6))
        self.assertTrue(np.all(kinds < 3))
        self.assertTrue(torch.isfinite(torch.tensor(scores)).all())

    @patch("normal_parts.surplus_views.aligned")
    def test_distractor_and_absent_core_veto_repair(self, align):
        net = SurplusViews(np.array([1, 1]))
        net.inventory = Mock(threshold=1, radius=20)
        net.inventory.model.locate.return_value = np.zeros((3, 2)), np.full(3, 3.0)
        net.limit = 1
        net.floor = 120
        net.core = (0, 12, 55, 25)
        views = np.full((3, 49, 106), 180, "uint8")
        align.return_value = views, None
        net.classify = Mock(return_value=(np.array([0, 1, 1]), np.array([3, 5, 1.0])))
        net.reorient = Mock(return_value=None)
        self.assertIsNone(net.predict(np.zeros((90, 90, 3), "uint8")))
        net.classify.return_value = (np.array([0, 1, 1]), np.full(3, 5.0))
        views[2, :, 20:40] = 0
        self.assertIsNone(net.predict(np.zeros((90, 90, 3), "uint8")))
        self.assertEqual(net.reorient.call_count, 2)

    def test_logical_check_precedes_surface_and_respects_ablation(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = Mock()
        mask = np.eye(10, dtype=bool)
        model.surplus_views = Mock()
        model.surplus_views.predict.return_value = mask
        image = np.zeros((10, 10, 3), "uint8")
        score, events = model.predict(image)
        self.assertEqual(events, ["surplus_views"])
        np.testing.assert_array_equal(score > 0, mask)
        model.mobile.predict.assert_not_called()
        model.surplus_views.predict.reset_mock()
        self.assertEqual(model.predict(image, relations=False)[1], [])
        model.surplus_views.predict.assert_not_called()

    def test_weak_proposal_needs_recurrent_training_support(self):
        net = SurplusViews(np.array([1, 1]))
        net.inventory = Mock(radius=6)
        net.anchors = np.array([[30.0, 40.0], [31.0, 42.0], [160.0, 10.0]])
        self.assertTrue(net.supported(np.array([32.0, 41.0])))
        self.assertFalse(net.supported(np.array([160.0, 10.0])))
        self.assertFalse(net.supported(np.array([100.0, 15.0])))

    @patch("normal_parts.surplus_views.aligned")
    def test_recovery_requires_type_and_confirmation(self, align):
        net = SurplusViews(np.array([1, 1]))
        net.inventory = Mock(radius=6)
        net.anchors = np.array([[30.0, 40.0], [31.0, 42.0]])
        points = np.array([[20.0, 20.0], [30.0, 30.0], [70.0, 90.0], [30.0, 40.0]])
        net.inventory.model.candidates.return_value = (
            points,
            np.array([4.0, 3.0, 1.0, 0.0]),
        )
        image = np.zeros((100, 100, 3), "uint8")
        views = np.full((2, 49, 106), 180, "uint8")
        grids = np.zeros((2, 49, 106, 2))
        align.return_value = views, grids
        net.core = (0, 12, 55, 25)
        net.limit = 1
        net.floor = 120
        net.classify = Mock(return_value=(np.array([0, 1]), np.full(2, 5.0)))
        self.assertIsNone(net.recover(image, points[:2]))
        net.inventory.model.candidates.assert_not_called()
        net.classify.return_value = (np.array([0, 0]), np.full(2, 5.0))
        pose = (views[0], grids[0], 1)
        net.reorient = Mock(side_effect=[pose, None, None, None, None])
        net.resolve = Mock(return_value=np.eye(100, dtype=bool))
        self.assertIsNone(net.recover(image, points[:2]))
        net.reorient.side_effect = [pose, pose, None, None, None]
        np.testing.assert_array_equal(
            net.recover(image, points[:2]), np.eye(100, dtype=bool)
        )

    def test_strong_only_control_skips_recovery(self):
        net = SurplusViews(np.array([1, 1]))
        net.inventory = Mock(threshold=1)
        net.inventory.model.locate.return_value = (
            np.zeros((3, 2)),
            np.array([4.0, 3.0, 0.5]),
        )
        net.recover = Mock()
        net.recovery = False
        self.assertIsNone(net.predict(None))
        net.recover.assert_not_called()
        net.recovery = True
        self.assertIs(net.predict(None), net.recover.return_value)
