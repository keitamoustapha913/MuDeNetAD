import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_item_depth as depth


class ItemDepthTest(unittest.TestCase):
    def test_constant_surface_has_no_local_contrast(self):
        image = np.full((64, 64, 3), 100, "B")
        features = depth.describe(image)
        self.assertEqual(features.shape, (32, 32, 21))
        self.assertFalse(features[:, :, 3:].any())

    def test_query_cannot_change_training_or_other_scores(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(2, 2, 32, 32, 21)).astype("f")
        query = train.copy()
        query[0, 0, 16, 16] += 10
        scores = depth.distances(train, query)
        self.assertGreater(scores[0, 0, 16, 16], 10)
        self.assertLess(scores[1].max(), 1e-5)
        query[1] *= 100
        np.testing.assert_allclose(scores[0], depth.distances(train, query)[0])
        self.assertFalse(scores[:, :, 0].any())

    def test_projection_uses_item_frame_and_only_connected_evidence(self):
        frame = np.array([[[1, 0, 20], [0, 1, 5]]], dtype="f")
        scores = np.zeros((1, 32, 32), "f")
        scores[:, 15:19, 15:19] = 5
        scores[:, 5:8, 5:8] = 3
        mask = depth.outline(scores, frame, 4, (90, 100))
        self.assertTrue(mask[37, 52])
        self.assertFalse(mask[17, 32])
        self.assertFalse(depth.outline(scores, frame, 5, (90, 100)).any())

    @patch.object(depth.interior, "centers", side_effect=[None, [(16, 16, 1)]])
    def test_failed_detection_is_local_to_one_image(self, _centers):
        cell = np.ones((32, 32), bool)
        images = np.full((2, 64, 64, 3), 100, "B")
        _, frames = depth.crops(images, cell, (1, 10))
        scores = np.ones((2, 1, 32, 32), "f")
        proposals = depth.proposals(scores * 0.5, scores, frames, cell.shape)
        self.assertEqual(set(proposals), {1})
