import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.mobile_transplant import MobileTransplant, edit, train
from normal_parts.shared_inventory import SharedInventory


class TransplantTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((95, 99, 3), "uint8")
        self.model = MobileTransplant()
        self.model.region = np.s_[10:35, 10:35]
        self.model.limit = 1
        self.model.net = Mock()
        self.logits = np.full((48, 50), -4.0, "f")
        self.model.net.raw.return_value = self.logits

    def test_dim_copy_retains_source_mask(self):
        _, b = edit(self.image, self.image, np.random.default_rng(42))
        self.assertFalse(b.any())
        src = self.image.copy()
        src[30:60, 30:60] = 240
        result, target = edit(src, self.image, np.random.default_rng(42))
        self.assertGreater(target.sum(), 0)
        self.assertLess(result.max(), src.max())
        self.assertGreater(result.max(), 0)
        self.assertFalse(self.image.any())

    def test_training_is_repeatable(self):
        data = np.stack([self.image, self.image + 200])
        a, b = [train(data, 42, steps=2) for _ in range(2)]
        for k, t in a.state_dict().items():
            self.assertTrue(torch.equal(t, b.state_dict()[k]))

    def test_calibration_excludes_validation_maximum(self):
        self.logits[15:30, 15:30] = 2
        with patch("normal_parts.mobile_transplant.train", return_value=self.model.net):
            model = MobileTransplant.learn(
                self.image[None], [self.image], (0, 0, 95, 95), 5, 7
            )
        self.assertIsNone(model.predict(self.image))
        self.logits[15:30, 15:30] = 3
        self.assertTrue(model.predict(self.image)[40, 40])

    def test_perimeter_and_bright_material_do_not_trigger(self):
        self.logits[0:5, :] = 10
        self.assertIsNone(self.model.predict(self.image))
        self.logits[16:29, 16:29] = 3
        self.assertIsNone(self.model.predict(self.image + 220))
        result = self.model.predict(self.image)
        self.assertTrue(result[40, 40])
        self.assertFalse(result[4, 40])

    def test_existing_decisions_and_ablation_bypass(self):
        model = object.__new__(SharedInventory)
        model.mobile = Mock()
        model.pair = None
        model.transplant = Mock()
        mask = np.zeros(self.image.shape[:2], bool)
        model.mobile.predict.return_value = mask, "extra"
        self.assertEqual(model.predict(self.image)[1], ["extra"])
        model.mobile.predict.return_value = mask, "none"
        model.neural_surface = False
        self.assertEqual(model.predict(self.image)[1], [])
        model.transplant.predict.assert_not_called()
        model.neural_surface = True
        model.transplant.predict.return_value = ~mask
        self.assertEqual(model.predict(self.image)[1], ["transplanted_texture"])
