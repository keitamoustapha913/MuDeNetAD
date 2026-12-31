import unittest
from unittest.mock import Mock

import numpy as np
import torch

from moving_material import choose, fit, material


class MaterialTest(unittest.TestCase):
    def test_discovers_asymmetric_material_from_contrast(self):
        x = np.full((10, 6, 24, 24), 120, "B")
        x[:, :3, 3:9, 10:22] = 20
        x[0, :3] = 240
        target = np.zeros((24, 24), bool)
        target[3:9, 10:22] = True
        np.testing.assert_array_equal(material(x), target)
        self.assertIsNone(fit(np.zeros_like(x), 42))
        with self.assertRaises(ValueError):
            material(x[:, :3])

    def test_decoder_only_emits_material_and_preserves_rng(self):
        x = np.random.default_rng(42).integers(0, 40, (8, 4, 24, 24), dtype="B")
        x[:, :2, 5:14, 3:9] += 160
        state = torch.get_rng_state()
        score, maps = fit(x, 7, steps=6, absolute=True, full=True)(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(score.shape, (8, 4))
        self.assertTrue(np.isfinite(score).all())
        self.assertFalse(maps[:, :, ~material(x)].any())

    def test_replacement_is_conditional_on_both_shortage_and_novelty(self):
        base = Mock()
        mask = np.zeros((20, 30), bool)
        base.predict.return_value = [
            ("missing", mask),
            ("missing", mask),
            ("normal", mask),
        ]
        xy = np.tile([[6, 6], [20, 6]], (3, 1, 1))
        maps = np.ones((3, 2, 24, 24), "f")
        maps[:, 0, :8] = 0
        scores = np.array([[4, 3], [2, 1], [4, 2]])

        def network(c):
            return c, maps

        for mode, point in [("rank", 6), ("area", 20)]:
            result = list(
                choose(
                    base, xy, None, mask, 2, network, np.array([[1, 2]]), scores, mode
                )
            )
            self.assertEqual([r for r, m in result], ["partial", "missing", "normal"])
            self.assertTrue(result[0][1][6, point])
