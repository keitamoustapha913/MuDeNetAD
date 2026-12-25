import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.mobile_excess import MobileExcess, bounds, refine
from normal_parts.shared_inventory import SharedInventory


class ExcessTest(unittest.TestCase):
    def setUp(self):
        self.model = MobileExcess()
        self.model.types = Mock(expected=np.array([2, 2]))
        self.model.limit = 3
        self.model.radius = 15

    def test_requires_an_interior_peak(self):
        for profile in ([1, 1, 1], [3, 2, 0], [1, 2, 3]):
            self.assertIsNone(bounds(np.array(profile), 10))
        np.testing.assert_allclose(bounds(np.array([0.0, 3.0, 0.0]), 10), [3, 15])

    def test_hidden_features_use_normalization(self):
        self.model.types.mean = np.array([3, 5])
        self.model.types.scale = np.array([2, 4])
        self.model.types.net = torch.nn.Sequential(
            torch.nn.Identity(), torch.nn.ReLU(), torch.nn.Sigmoid()
        )
        np.testing.assert_equal(self.model.encode(np.array([[1, 13]])), [[0, 2]])

    def select(self, labels, distances):
        self.model.types.identify.return_value = (np.array(labels), None)
        self.model.distance = Mock(return_value=np.array(distances))
        return self.model.select(np.zeros((len(labels), 48)))[1:]

    def test_unique_insertion(self):
        active, novel = self.select([0, 0, 1, 1, 1], [1, 1, 3, 4, 0])
        self.assertTrue(novel)
        np.testing.assert_equal(active, [False, False, False, True, False])

    def test_unresolved_insertion_preserves_group(self):
        for distances in ([1, 1, 1, 3, 2], [4, 1, 1, 1, 1], [1, 1, 4, 4, 1]):
            active, novel = self.select([0, 0, 1, 1, 1], distances)
            self.assertFalse(novel)
            np.testing.assert_equal(active, [False, False, True, True, True])

    def test_no_excess(self):
        active, novel = self.select([0, 0, 1, 1], [1, 1, 1, 4])
        self.assertFalse(novel or active.any())

    def test_recenters_and_preserves_hole(self):
        y, x = np.ogrid[:85, :85]
        d = np.hypot(x - 41, y - 42)
        image = (
            np.repeat(((d >= 10) & (d <= 20))[:, :, None], 3, axis=2).astype("uint8")
            * 255
        )
        point = np.array([43, 40, 1])
        center, _ = refine(image, point, 15)
        np.testing.assert_allclose(center, [41, 42], atol=1)
        self.model.select = Mock(return_value=(np.array([0]), np.array([True]), True))
        mask, event = self.model.predict(image, point[None])
        self.assertEqual(event, "unfamiliar_part")
        self.assertTrue(mask[42, 56])
        self.assertFalse(mask[42, 41] or mask[42, 69])

    def test_shared_control_and_fallback(self):
        model = object.__new__(SharedInventory)
        model.mobile = Mock()
        model.excess = Mock()
        mask = np.eye(4, dtype=bool)
        model.mobile.predict.return_value = mask, "extra"
        image = np.zeros((4, 4, 3), "uint8")
        model.excess.predict.return_value = ~mask, "unfamiliar_part"
        model.neural_surface = False
        self.assertEqual(model.predict(image)[1], ["extra"])
        model.excess.predict.assert_not_called()
        model.neural_surface = True
        result, events = model.predict(image)
        np.testing.assert_equal(result > 0, ~mask)
        self.assertEqual(events, ["unfamiliar_part"])
        model.excess.predict.return_value = None
        np.testing.assert_equal(model.predict(image)[0] > 0, mask)
