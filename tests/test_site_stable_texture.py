import unittest

import numpy as np
import torch

from normal_parts import site_stable_texture as texture


class StableTextureTest(unittest.TestCase):
    def test_patch_variation_and_whole_region_drift(self):
        x = np.random.default_rng(42).normal(size=(80, 100, 12))
        self.assertTrue(texture.stable(x))
        self.assertFalse(texture.stable(x + np.arange(80)[:, None, None]))
        self.assertFalse(texture.stable(np.zeros_like(x)))

    def test_only_empty_or_whole_region_predictions_change(self):
        field = np.zeros((12, 12, 2), "f")
        field[5, 5, 0] = 2
        field[8, 8, 1] = 3

        def predict(area):
            return texture.candidates(field, (96, 96), 1024, area)

        self.assertEqual(predict(32), {})
        self.assertNotIn("joint", predict(1024))
        self.assertIn("joint", predict(0))
        masks = predict(1024)
        self.assertTrue(masks["memory"][40, 40])
        self.assertFalse(masks["texture"][40, 40])
        self.assertTrue(masks["refined"][64, 64])
        self.assertTrue(masks["refined"][40, 40])
        field[:] = 1
        self.assertEqual(predict(0), {})

    def test_training_preserves_rng_and_finds_unfamiliar_patches(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8, 8, 8, 12)).astype("f")
        state = torch.get_rng_state()
        score = texture.responses(x, np.ones((8, 8), bool), 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(
            np.all(score(x + 10).mean((0, 1, 2)) > score(x).mean((0, 1, 2)))
        )

    def test_other_products_keep_counts(self):
        rows = [(True, False, 0, 0, 0)]
        result = texture.extend(None, {42: {"local_vote": rows}}, {}, {})
        for key in texture.METHODS:
            self.assertEqual(result[42][key], rows)
