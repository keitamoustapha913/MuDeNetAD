import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.local_evidence import LocalEvidence
from normal_parts.patch_deformation import deform, learn
from normal_parts.shared_inventory import SharedInventory


class DeformationTests(unittest.TestCase):
    def test_examples_include_identity_and_local_displacements(self):
        y, x = torch.meshgrid(
            torch.arange(48) - 23.5, torch.arange(48) - 23.5, indexing="ij"
        )
        template = (abs(y) < 6).float()
        centers = torch.stack([x, y], -1)[template.bool()]
        images = (template * 200).expand(12, -1, -1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            warped, mask = deform(images, template, centers, x, y)
        torch.testing.assert_close(warped[::3], images[::3], atol=0.001, rtol=0)
        self.assertFalse(mask[::3].any())
        self.assertTrue(mask[1::3].flatten(1).any(1).all())
        self.assertFalse(mask[:, 0].any())
        self.assertTrue((abs(warped - images)[mask] > 10).any())

    def test_training_is_repeatable_and_flat_data_abstains(self):
        samples = np.zeros((6, 48, 48), "uint8")
        with torch.random.fork_rng(devices=[]):
            self.assertIsNone(learn(samples, 42, steps=1))
            samples[:, 8:32, 13:29] = 200
            a, b = [learn(samples, 42, steps=2)(samples) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, samples.shape)
        self.assertTrue(((a >= 0) & (a <= 1)).all())

    def test_silent_and_dismissed_cases_allow_deformation(self):
        obj = object.__new__(SharedInventory)
        obj.mobile = Mock()
        obj.patch_deformation = Mock()
        obj.local_evidence = LocalEvidence([(1, 200, 200)])
        im = np.zeros((80, 80, 3), "uint8")
        mask = np.zeros((80, 80), "f")
        candidate = mask > 0
        candidate[:10] = True
        obj.patch_deformation.predict.return_value = candidate
        obj.primary = Mock(return_value=(mask, []))
        self.assertEqual(obj.predict(im)[1], ["patch_deformation"])
        obj.primary.return_value = (mask + 0.95, ["local_damage"])
        with patch("normal_parts.local_evidence.observation", return_value=(1, 50, 20)):
            out, events = obj.predict(im)
            self.assertEqual(events, ["patch_deformation"])
            np.testing.assert_array_equal(out > 0, candidate)
        obj.patch_deformation.predict.reset_mock()
        obj.primary.return_value = (mask + 0.95, ["type_shortage"])
        self.assertEqual(obj.predict(im)[1], ["type_shortage"])
        obj.primary.return_value = (mask + 0.95, [])
        self.assertEqual(obj.predict(im)[1], [])
        obj.neural_surface = False
        obj.primary.return_value = (mask, [])
        self.assertEqual(obj.predict(im)[1], [])
        obj.patch_deformation.predict.assert_not_called()
