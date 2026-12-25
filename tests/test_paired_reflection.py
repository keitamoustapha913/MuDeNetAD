import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.paired_reflection import (
    PairedReflection,
    encode,
    fit,
    profiles,
    views,
)
from normal_parts.shared_inventory import SharedInventory


class ReflectionTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 100, 3), "uint8")

    def test_partial_loss_and_global_exposure(self):
        data = torch.full((8, 32), 200.0)
        x = encode(data, 20)
        torch.testing.assert_close(x, encode(data * 0.6, 20))
        partial = data.clone()
        partial[:, 16:] *= 0.6
        self.assertTrue((encode(partial, 20).sum(1) > 0).all())
        self.assertTrue(torch.isfinite(encode(torch.zeros_like(data), 20)).all())
        net = fit(data.numpy(), 20, 42, steps=80)
        with torch.no_grad():
            self.assertTrue((net(encode(partial, 20)) > net(x)).all())

    def test_profile_size_and_offset(self):
        a = np.zeros((81, 81), "uint8")
        a[30:35, 30:51] = 240
        b = np.roll(a, 12, axis=0)
        x = profiles([a, b], (1.4, 2.0))
        np.testing.assert_equal(x[0], x[1])
        self.assertEqual(x.max(), 240)
        self.assertGreaterEqual(x.shape[1], 21)

    def test_weak_landmarks_abstain(self):
        inv = Mock(threshold=1)
        inv.model.locate.return_value = (None, [1.5, 0.9])
        self.assertEqual(views(self.image, inv, None), [])
        self.assertIsNone(PairedReflection.learn(inv, None, [self.image], [], 42))

    @patch("normal_parts.paired_reflection.views")
    def test_projects_only_unusual_landmark(self, observe):
        model = PairedReflection()
        model.size = (1.0, 2.0)
        model.limit = 3
        model.inventory = Mock(radius=10)
        model.extent = None
        observe.return_value = [
            (None, np.array([25.0, 40.0]), np.array([1.0, 0.0])),
            (None, np.array([75.0, 40.0]), np.array([0.0, 1.0])),
        ]
        model.scores = Mock(return_value=np.array([3.0, 3.1]))
        mask = model.predict(self.image)
        self.assertFalse(mask[40, 25] or mask[47, 75])
        self.assertTrue(mask[40, 83])
        model.scores.return_value = np.array([2.0, 3.0])
        self.assertIsNone(model.predict(self.image))

    def test_only_silent_predictions_are_eligible(self):
        model = object.__new__(SharedInventory)
        model.mobile = Mock()
        model.reflection = Mock()
        model.pair = None
        mask = np.zeros(self.image.shape[:2], bool)
        model.mobile.predict.return_value = mask, "local_damage"
        self.assertEqual(model.predict(self.image)[1], ["local_damage"])
        model.reflection.predict.assert_not_called()
        model.mobile.predict.return_value = mask, "none"
        model.reflection.predict.return_value = ~mask
        self.assertEqual(model.predict(self.image)[1], ["paired_reflection"])
        model.neural_surface = False
        self.assertEqual(model.predict(self.image)[1], [])
        model.reflection.predict.assert_called_once()
