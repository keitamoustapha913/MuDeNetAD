import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import site_dim_mask as masks
from normal_parts.site_dim_span import DimSpan
from normal_parts.site_inventory import Inventory


class DimMaskTest(unittest.TestCase):
    def test_synthetic_pairs_and_refit(self):
        images = np.zeros((2, 112, 224, 3), "B")
        parts = np.full((1, 2, 49, 106), 200, "B")
        patterns = np.zeros((2, 49, 106), "B")
        patterns[:, 16:32, :55] = 1
        data = list(masks.generate(images, parts, patterns, 42))
        for features, target in data:
            self.assertEqual(features.shape, (3, 112, 224))
            self.assertEqual(target.shape, (56, 112))
            self.assertTrue(target.any())
        state = torch.random.get_rng_state()
        net = masks.fit(data, 7, steps=2)
        again = masks.fit(data, 7, steps=2)
        for a, b in zip(net.parameters(), again.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(0 < masks.calibrate(net, data) < 1)
        self.assertIsNone(masks.learn(images, images, parts, patterns[:1], 7))
        self.assertFalse(images.any())

    def test_only_complete_an_unchanged_dim_warning(self):
        image = np.zeros((140, 240, 3), "B")
        blank = np.zeros(image.shape[:2], bool)
        mask = blank.copy()
        mask[50:70, 100:140] = True
        review = DimSpan((), 0, (), segmenter=(None, 0.4))
        model = Inventory(Mock(), dim_span=review)
        prob = np.zeros_like(mask, dtype="f")
        prob[55, 95:100] = 0.6
        with (
            patch.object(model, "_inventory", return_value=blank) as base,
            patch.object(review, "measure", return_value=(1, mask)),
            patch.object(masks, "probability", return_value=prob) as segment,
        ):
            result = model.predict(image)
            self.assertTrue(result[mask].all())
            self.assertEqual(result.sum(), mask.sum() + 5)
            model.smooth_span = Mock()
            replacement = np.roll(mask, 20, axis=1)
            model.smooth_span.predict.return_value = replacement
            self.assertIs(model.predict(image), replacement)
            model.smooth_span = None
            base.return_value = mask
            self.assertIs(model.predict(image), mask)
            segment.assert_called_once()

    def test_projection_back_to_image_coordinates(self):
        image = np.zeros((300, 400, 3), "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[40:100, 300:310] = True
        net = torch.nn.Conv2d(3, 1, 1, stride=2)
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.zeros_(net.bias)
        prob = masks.probability(net, image, mask)
        self.assertEqual(prob.shape, mask.shape)
        self.assertAlmostEqual(prob[70, 305], 0.5)
        self.assertEqual(prob[200, 30], 0)
