import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_insert_shapes as shapes


class InsertShapesTest(unittest.TestCase):
    def test_examples_are_repeatable_and_keep_clean_negatives(self):
        images = [np.full((96, 96, 3), 80, np.uint8)]
        pieces = np.full((2, 64, 128), 160, np.uint8)
        args = images, pieces, np.array([[48, 48]]), 7
        features, masks = shapes.examples(*args, n=4)
        self.assertEqual(features.shape, (4, 5, 96, 96))
        self.assertFalse(masks[::2].any())
        self.assertTrue(masks[1::2].flatten(1).any(1).all())
        torch.testing.assert_close((features, masks), shapes.examples(*args, n=4))
        self.assertTrue((images[0] == 80).all())

    def test_no_training_support(self):
        blank = np.zeros((96, 96, 3), np.uint8)
        self.assertIsNone(shapes.fit([blank], [blank]))
        self.assertIsNone(shapes.fit([blank], []))

    def test_outline_stays_on_selected_object(self):
        z = np.full((24, 24), -8.0)
        z[5:15, 2:4] = 4
        z[5:15, 15:21] = 6
        part = np.zeros_like(z, bool)
        part[:, :8] = True
        mask = shapes.outline(z, part, -2, (96, 96))
        self.assertTrue(mask[40, 12])
        self.assertFalse(mask[:, 32:].any())
        self.assertIsNone(shapes.outline(z, part, 5, (96, 96)))

    def test_validation_blocks_equal_strength_and_preserves_prior(self):
        z = np.full((24, 24), -8.0)
        z[3:21, 10:12] = 4
        region = np.ones_like(z, bool)
        ref = shapes.Reference(
            region, region.astype(float), 600, 110, 200, 90, 12, 0.05, 0.1
        )
        image = np.zeros((96, 96, 3), np.uint8)
        with patch.object(shapes.faint, "reflect", return_value=z):
            model = shapes.calibrate(None, ref, [image])
            self.assertGreater(model.limit, 0)
            self.assertIsNone(shapes.propose(model, image, 0))
            model.limit = 0
            self.assertIsNotNone(shapes.propose(model, image, 0))
            self.assertIsNone(shapes.propose(model, image, 100))
            self.assertIsNone(shapes.propose(model, image, 2000))
