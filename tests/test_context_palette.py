import unittest

import numpy as np
import torch

from context_palette import features, field, fit, palette, sample
from context_palette_audit import records


class PaletteTest(unittest.TestCase):
    def test_channels(self):
        image = np.full((8, 9, 3), [0, 128, 255], dtype=np.uint8)
        bank = sample([image])
        state = torch.get_rng_state()
        net = fit(bank, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        table = palette(net)
        value = net(features(torch.tensor([[1.5, 129.5, 253.5]]))).item()
        np.testing.assert_allclose(field(table, image), value, atol=1e-5)
        np.testing.assert_allclose(table, palette(fit(bank, 42, steps=2)))

    def test_record_coverage(self):
        truth = {"item": {"a": 10, "b": 0}}
        run = [4.0, 1.0, 3.0, [{"a": [10, 5, 7]}, {}]]
        data = [["item", truth["item"], {"42": run, "7": run}]]
        result = records(data, truth)
        self.assertEqual(result["7_mass"]["item"]["a"], [10, 0, 0])
        self.assertEqual(result["42_peak"]["item"]["a"], [10, 5, 7])
        self.assertEqual(result["42_joint"]["item"]["a"], [10, 0, 0])
        with self.assertRaises(ValueError):
            records(data * 2, truth)
        run[-1][0]["a"] = [10, 8, 7]
        with self.assertRaises(ValueError):
            records(data, truth)

    def test_fallback_preserves_warnings(self):
        from unittest.mock import Mock

        from context_palette import PaletteFallback

        first, second = Mock(), Mock()
        inspector = PaletteFallback(first, second)
        image = np.zeros((8, 8, 3), np.uint8)
        mask = np.eye(8, dtype=bool)
        first.predict.return_value = mask
        self.assertIs(inspector.predict(image, mask.shape), mask)
        second.predict.assert_not_called()
        first.predict.return_value = np.zeros_like(mask)
        second.predict.return_value = mask
        self.assertIs(inspector.predict(image, mask.shape), mask)
        second.predict.assert_called_once_with(image, mask.shape)
