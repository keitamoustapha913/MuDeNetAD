"""Checks on estimation of the component frame and localization of thin damage."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_inventory import SharedInventory
from normal_parts.zone_extension import (
    ZoneExtension,
    examples,
    fit,
    frame,
    response,
    synth,
)


class ExtensionTest(unittest.TestCase):
    def setUp(self):
        self.obs = np.zeros((112, 112, 2), "f")
        self.obs[50:63, 27:68, 0] = 1
        self.obs[55:58, 68:100, 1] = 1
        self.image = np.uint8(
            self.obs[:, :, :1] * [25, 80, 228] + self.obs[:, :, 1:] * [24, 55, 80]
        )
        self.model = SimpleNamespace(
            regions=[(0, 0, 112)],
            background=np.zeros_like(self.image)[None],
            channels=(2, 0, 203),
            mass=self.obs.sum(),
        )

    def test_alignment_faces_weak_material(self):
        for i in range(4):
            observed = np.rot90(self.obs, i)
            mat = frame(observed)
            centers = [
                np.mean(np.argwhere(layer), axis=0)[::-1]
                for layer in observed.transpose(2, 0, 1)
            ]
            np.testing.assert_allclose(
                mat @ np.append(centers[0], 1), [10, 32], atol=1e-5
            )
            tip = mat @ np.append(centers[1], 1)
            self.assertGreater(tip[0], 40)
            self.assertAlmostEqual(tip[1], 32)
        self.assertIsNone(frame(self.obs * 0))

    def test_blank_and_insufficient_examples_abstain(self):
        self.assertIsNone(
            ZoneExtension.learn(self.model, [self.image], [self.image], 42)
        )
        network = Mock()
        score, mask = response(self.model, network, self.image * 0)
        network.assert_not_called()
        self.assertEqual(score, 0)
        self.assertFalse(mask.any())

    def test_edits_and_reproducibility(self):
        normals, clean = examples(self.model, [self.image])
        self.assertEqual(len(clean), 1)
        tile, tail = clean[0]
        self.assertTrue(tail[32, 50])
        self.assertFalse(tail[32, 20])
        for bend in (True, False):
            edited, target = synth(clean[0], np.random.default_rng(42), bend)
            self.assertTrue(target.any())
            self.assertFalse(np.array_equal(edited, tile))
            if bend:
                self.assertTrue(target[:28].any() or target[36:].any())

        def once():
            net = fit((normals, clean), 42, steps=1)
            return net(torch.from_numpy(np.stack(normals))).detach().numpy()

        np.testing.assert_array_equal(once(), once())

    def test_inverse_projection_and_threshold(self):
        net = Mock()
        pred = torch.full((1, 32, 40), -2.0)
        pred[:, 15:17, 23:30] = 2
        net.return_value = pred
        for i in range(4):
            score, mask = response(self.model, net, np.rot90(self.image, i))
            self.assertEqual(score, 28.0)
            restored = np.rot90(mask, -i)
            self.assertTrue(restored[56, 89])
            self.assertFalse(restored[56, 47])
        with patch("normal_parts.zone_extension.fit", return_value=net):
            model = ZoneExtension.learn(self.model, [self.image] * 32, [self.image], 42)
            self.assertIsNone(model.predict(self.image))
            pred[:, 15:17, 23:30] = 3
            self.assertIsNotNone(model.predict(self.image))

    def test_inventory_and_surface_take_priority(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        mask = self.image.any(2)
        model.zone_extension = Mock()
        model.zone_extension.predict.return_value = mask
        for missing, extra in [(1, 0), (0, 1), (1, 1)]:
            model.support.predict.return_value = mask, missing, extra
            model.predict(self.image)
        model.support.predict.return_value = mask, 0, 0
        model.zone_surface = Mock()
        model.zone_surface.predict.return_value = mask
        self.assertEqual(model.predict(self.image)[1], ["zone_damage"])
        model.zone_extension.predict.assert_not_called()
        model.zone_surface.predict.return_value = None
        self.assertEqual(model.predict(self.image)[1], ["zone_extension"])
