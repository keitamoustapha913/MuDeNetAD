import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.color_evidence import ColorEvidence, fit, inputs, select
from normal_parts.shared_inventory import SharedInventory


class ColorEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((32, 32), bool)
        self.mask[10:20, 10:20] = True
        self.scores = np.zeros(self.mask.shape, "f")
        self.scores[self.mask] = 20
        self.image = np.zeros((*self.mask.shape, 3), "uint8")

    def test_features(self):
        row = torch.tensor([[104.0, 128.0, 152.0]])
        torch.testing.assert_close(inputs(row), torch.tensor([[0.0, 1.0, 1.0]]))

    def test_reproducible_fit(self):
        images = np.stack([self.image, self.image + 60])
        a, b = [fit(images, 42, steps=4) for _ in range(2)]
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_two_thresholds_and_unrelated_regions(self):
        self.scores[10, 10:20] = 3.5
        self.scores[9, 10:20] = 3.5
        self.scores[20, 10:20] = 5
        self.scores[1:6, 1:6] = 30
        result = select(self.mask, self.scores, 0.2)
        self.assertTrue(result[10, 12] and result[20, 12])
        self.assertFalse(result[9, 12] or result[2, 2])

    def test_unreliable_color_preserves_alert(self):
        for scores in [
            self.scores * 0.1,
            self.scores + 20,
            self.scores * (np.arange(32) < 13),
        ]:
            self.assertIs(select(self.mask, scores, 0.2), self.mask)

    @patch("normal_parts.color_evidence.fit")
    def test_normal_color_and_region_scale(self, fit_net):
        a = ColorEvidence.learn(self.image[None], [(0, 0, 20, 20)], 42)
        image = self.image.copy()
        image[:, :, 1] = 204
        b = ColorEvidence.learn(image[None], [(0, 0, 10, 10)], 42)
        self.assertLess(a.fraction, b.fraction)
        self.assertAlmostEqual(b.fraction, 0.2)
        self.assertEqual(b.maximum, 50)
        self.assertIs(b.refine(image, self.mask, ["unusual_color"]), self.mask)
        self.assertIs(a.refine(image, self.mask, ["extra"]), self.mask)
        fit_net.return_value.assert_not_called()

    def test_inventory_dispatch(self):
        model = object.__new__(SharedInventory)
        model.mobile = Mock()
        model.mobile.predict.return_value = self.mask, "unusual_color"
        model.color_evidence = Mock()
        model.color_evidence.refine.return_value = ~self.mask
        out, events = model.predict(self.image)
        self.assertEqual(events, ["unusual_color"])
        np.testing.assert_equal(out > 0, ~self.mask)
        model.neural_surface = False
        np.testing.assert_equal(model.predict(self.image)[0] > 0, self.mask)
        model.color_evidence.refine.assert_called_once()
