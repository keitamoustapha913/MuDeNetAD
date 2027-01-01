import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_blends import Inspector, bank, distances, embed, regions


class BlendTests(unittest.TestCase):
    def test_isolate_materials_and_ignore_thin_lines(self):
        probs = torch.zeros(128, 160, 4)
        probs[10:60, 12:62, 0] = 1
        probs[70:120, 90:140, 1] = 1
        probs[61:65, :, 2] = 1
        probs[10:16, 115:120, 3] = 1
        masks = regions(torch.nn.Identity(), probs.reshape(1, -1, 4))
        self.assertEqual(len(masks), 2)
        self.assertTrue(masks[0][25, 25] and masks[1][85, 100])
        self.assertFalse(masks[0][62].any())

    def test_distribution_ignores_order_inside_each_region(self):
        x = torch.arange(80, dtype=torch.float32).reshape(1, 8, 10) / 30
        left = np.arange(8).reshape(2, 4) < 4
        masks = [left, ~left]
        a = embed(x, masks)
        b = embed(x[:, [1, 2, 3, 0, 7, 5, 4, 6]], masks)
        torch.testing.assert_close(a, b)
        c = embed(x.roll(4, 1), masks)
        self.assertGreater(distances(a, c).min().item(), 0.1)

    def test_calibration_keeps_reference_groups_separate(self):
        ref = torch.tensor([[[0.0]] * 5 + [[100.0]], [[4.0]] * 6])
        q = torch.tensor([[[0.0], [2.0]], [[4.0], [1.0]]])
        torch.testing.assert_close(
            distances(q, ref), torch.tensor([[0.0, 2.0], [0.0, 3.0]])
        )

    def test_texture_bank(self):
        im = np.full((99, 151, 3), 100, np.uint8)
        x = bank([im])
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(x.shape, (1, 128 * 160, 10))

    def test_fallback(self):
        prior = Mock()
        prior.predict.return_value = np.eye(2, dtype=bool)
        detector = Mock()
        detector.predict.return_value = np.zeros((2, 2), bool)
        for alternate in [None, detector]:
            np.testing.assert_array_equal(
                Inspector(prior, alternate).predict(None), prior.predict.return_value
            )
        detector.predict.return_value = ~np.eye(2, dtype=bool)
        np.testing.assert_array_equal(
            Inspector(prior, detector).predict(None), detector.predict.return_value
        )

    def test_require_two_variable_mixtures(self):
        from normal_parts.shared_blends import exchangeable

        stable = (30, 2, 4)
        self.assertTrue(exchangeable([stable, stable]))
        self.assertFalse(exchangeable([stable, (30, 16, 1), (30, 1, 16), (0, 0, 0)]))

    def test_permutation_and_fixed_pattern(self):
        from normal_parts.shared_blends import select

        masks = [np.indices((128, 160))[1] < 80, np.indices((128, 160))[1] >= 80]
        a = (np.indices((128, 160)).sum(0) % 2).astype("B") * 220
        im = np.repeat(a[:, :, None], 3, axis=2)
        candidate = Mock(masks=masks)
        self.assertIsNone(select([im, 220 - im], candidate))
        for mask in masks:
            mask[[0, -1]] = False
            mask[:, [0, -1]] = False
        self.assertIsNone(select([im, im], candidate))
        self.assertIsNone(select([im, im], None))
        self.assertIs(select([im, 220 - im], candidate), candidate)
