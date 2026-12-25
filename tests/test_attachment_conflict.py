import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from normal_parts.attachment_layout import AttachmentLayout
from normal_parts.attachment_path import AttachmentPath
from normal_parts.compatibility import Compatibility
from normal_parts.landmark_pair import LandmarkPair
from normal_parts.shared_inventory import SharedInventory


class AttachmentConflictTests(unittest.TestCase):
    def setUp(self):
        pair = LandmarkPair()
        pair.matrix = None
        pair.gap_limit = 40
        pair.palette = np.arange(2)
        pair.layout = AttachmentLayout(
            np.array([2]),
            np.array([60.0]),
            Compatibility.learn([[0, 0], [1, 1]] * 64, 42),
            1.0,
        )
        pair.layout.path = AttachmentPath(np.array([4.0, 4.0, 4.0]), None)
        boxes = np.array(
            [[20.0, 50.0, 20.0, 70.0, 0.0], [110.0, 50.0, 20.0, 70.0, 0.0]]
        )
        pair.endpoints = SimpleNamespace(
            boxes=lambda im: boxes, vertical=False, width=5, pose_limit=19.0
        )
        pair.locate = lambda im: (im[:, :, 0], boxes[:, :2])
        pair.observe = lambda z, p: SimpleNamespace(features=None)
        pair.net = SimpleNamespace(classify=lambda x: np.zeros(2, dtype=int))
        self.pair = pair
        self.image = np.zeros((100, 130, 3), np.uint8)
        self.image[42, 30:35] = 1

    def test_difference_below_pose_limit_can_still_be_incompatible(self):
        self.assertIsNone(self.pair.attachment_conflict(self.image))
        self.image[42, 95:100] = 1
        self.assertIsNone(self.pair.attachment_conflict(self.image))
        self.image[42, 95:100] = 0
        self.image[58, 95:100] = 1
        self.assertLess(16, self.pair.endpoints.pose_limit)
        mask = self.pair.attachment_conflict(self.image)
        self.assertTrue(mask[35, 60] and mask[65, 60])
        self.assertFalse(mask[50, 60])
        self.pair.layout = None
        self.assertIsNone(self.pair.attachment_conflict(self.image))

    def test_respect_existing_evidence_and_disabled_relations(self):
        model = object.__new__(SharedInventory)
        model.check_attachments = True
        model.joint = Mock()
        mask = np.zeros(self.image.shape[:2], bool)
        mask[35, 60] = True
        model.joint.attachment_conflict.return_value = mask
        model.primary = Mock(return_value=(mask.astype("f"), []))
        model.predict(self.image)
        model.primary.return_value = (np.zeros_like(mask, dtype="f"), [])
        model.predict(self.image, relations=False)
        model.joint.attachment_conflict.assert_not_called()
        scores, events = model.predict(self.image)
        self.assertEqual(events, ["attachment_conflict"])
        np.testing.assert_array_equal(scores > 0, mask)
