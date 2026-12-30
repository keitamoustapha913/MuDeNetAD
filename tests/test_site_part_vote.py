import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_part_vote as vote


class PartVoteTests(unittest.TestCase):
    def test_intersection_of_group_medians(self):
        boxes = np.array([[[8, 8, 12, 10, 1]], [[10, 8, 12, 10, 1]]])
        labels = np.array([0, 1])
        np.testing.assert_array_equal(
            vote.common_boxes(boxes, labels, (20, 20)), [[4, 3, 10, 10]]
        )
        boxes[1, 0, 0] = 17
        self.assertIsNone(vote.common_boxes(boxes, labels, (24, 24)))
        boxes[1, 0, 0] = 8
        self.assertIsNone(vote.common_boxes(boxes, labels, (20, 9)))

    def test_single_variant_declines_without_query_training(self):
        x = np.zeros((4, 16, 16, 3), dtype="B")
        with patch.object(
            vote.discovery, "appearance_modes", return_value=np.zeros(4, int)
        ) as discover:
            masks = vote.compare(x, x[:1], x[:2], None, 42)
        discover.assert_called_once_with(x, 42)
        self.assertEqual(masks.shape, (2, len(vote.POLICIES) - 1, 16, 16))
        self.assertFalse(masks.any())

    def test_validation_disagreement_and_weak_matches(self):
        train = np.zeros((2, 12, 12, 3), dtype="B")
        train[1, :6] = 100
        sim = np.array([[0.9, 0], [0, 0.8], [0.9, 0], [0.1, 0.7], [0.1, 0.95]])
        scene = np.array([0, 1, 0, 0, 0])
        predicted = sim.argmax(1)
        outer = np.ones((12, 12), bool)
        outer[:, 0] = False
        args = (np.array([0, 1]), [(sim, predicted)], scene, outer)
        masks = vote.conflicts(train, 1, args)
        self.assertTrue(masks[0, 1].any())
        self.assertFalse(masks[0, 3].any())
        self.assertTrue(masks[1, 3].any())
        self.assertFalse(masks[1, 5, :, 0].any())
        predicted[2] = 1
        masks = vote.conflicts(train, 1, args)
        self.assertFalse(masks[:, 1].any())
        self.assertTrue(masks[:, 0].any())
