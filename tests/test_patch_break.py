import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.patch_break import PatchBreak, align, learn, patches, vote
from normal_parts.shared_inventory import SharedInventory


class PatchBreakTests(unittest.TestCase):
    def test_patch_excludes_spare_and_finds_offset(self):
        image = np.zeros((96, 96, 3), "uint8")
        image[36:46, 39:58] = 180
        pts = np.array([[47.5, 47.5, 3], [10, 20, -1]])
        tiles = patches([image], [pts])
        self.assertEqual(tiles.shape, (1, 1, 64, 64))
        template = tiles[0, 0, 6:54, 11:59]
        crops, delta = align(tiles, template)
        np.testing.assert_array_equal(delta, [[3, -2]])
        np.testing.assert_array_equal(crops[0], template)

    def test_predictions_are_restored_before_averaging(self):
        x = np.zeros((2, 48, 48), "f")
        x[0, 3:7, 11:29] = 1
        np.testing.assert_array_equal(vote(lambda z: z, x), x)

    def test_blank_templates_abstain(self):
        images = np.zeros((2, 96, 96, 3), "uint8")
        rows = np.tile([[45, 50, 2], [30, 20, -1]], (2, 1, 1))
        self.assertIsNone(PatchBreak.train(images, rows, images, rows, 7))

    def test_small_neural_fit_returns_finite_probabilities(self):
        samples = np.random.default_rng(42).integers(
            0, 255, (5, 48, 48), dtype=np.uint8
        )
        with torch.random.fork_rng(devices=[]):
            model = learn(samples, 7, steps=2)
            result = model(samples)
        self.assertEqual(result.shape, samples.shape)
        self.assertTrue(((result >= 0) & (result <= 1)).all())

    def test_no_overwrite_of_existing_alarm(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = Mock()
        model.patch_break = Mock()
        image = np.zeros((80, 80, 3), "uint8")
        blank = np.zeros(image.shape[:2], "f")
        model.primary = Mock(return_value=(blank, ["missing"]))
        self.assertEqual(model.predict(image)[1], ["missing"])
        model.primary.return_value = (blank + 0.9, [])
        model.predict(image)
        model.patch_break.predict.assert_not_called()
        model.primary.return_value = (blank, [])
        model.patch_break.predict.return_value = blank == 0
        self.assertEqual(model.predict(image)[1], ["patch_break"])
