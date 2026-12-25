import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.mobile_boundary import MobileBoundary, inputs, merge, patch
from normal_parts.shared_inventory import SharedInventory


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((41, 45), bool)
        self.mask[10:30, 10:30] = True
        self.image = np.full((41, 45, 3), 80, "uint8")

    def test_patch_preserves_normal_controls(self):
        rng = np.random.default_rng(42)
        image = np.full((80, 80), 90, "uint8")
        clean, y = patch(image, rng, 0)
        self.assertFalse(y.any())
        self.assertTrue((clean == 90).all())
        edited, y = patch(image, rng, 5)
        self.assertTrue(y.any())
        self.assertTrue((edited[y > 0] != 90).any())
        self.assertTrue((image == 90).all())
        x = inputs([clean, edited])
        self.assertEqual(x.shape, (2, 64, 64, 3))
        torch.testing.assert_close(
            x[0, :, :, 1:], torch.full_like(x[0, :, :, 1:], 128), atol=0.0001, rtol=0
        )

    def test_connected_evidence(self):
        score = np.zeros(self.mask.shape)
        score[12:16, 25:39] = 2
        score[21:23, 29:40] = 3
        score[33:39, 12:26] = 4
        result = merge(self.mask, score)
        self.assertTrue(result[14, 38])
        self.assertFalse(result[21, 30] or result[35, 17])
        self.assertTrue(result[11, 11])
        self.assertFalse(result[10, 10])

    def test_preserves_small_masks(self):
        small = np.eye(30, dtype=bool)
        np.testing.assert_equal(merge(small, np.ones(small.shape)), small)
        self.assertIsNone(MobileBoundary.learn([self.image], 42))

    def test_reflection_and_shape(self):
        model = MobileBoundary()
        model.net = lambda x: x[:, :, :, 0]
        gray = np.arange(41 * 45, dtype="uint8").reshape(41, 45)
        np.testing.assert_allclose(model.response(gray), gray)

    def test_only_active_for_neural_boundary_alerts(self):
        model = object.__new__(SharedInventory)
        model.mobile = Mock()
        model.boundary = Mock()
        model.boundary.refine.return_value = ~self.mask
        model.mobile.predict.return_value = self.mask, "boundary"
        result, events = model.predict(self.image)
        self.assertEqual(events, ["boundary"])
        np.testing.assert_equal(result > 0, ~self.mask)
        model.neural_surface = False
        np.testing.assert_equal(model.predict(self.image)[0] > 0, self.mask)
        model.neural_surface = True
        model.mobile.predict.return_value = self.mask, "local_damage"
        np.testing.assert_equal(model.predict(self.image)[0] > 0, self.mask)
        model.boundary.refine.assert_called_once()
