import unittest

import numpy as np
import torch

from normal_parts.quiet_patch import propose, texture
from normal_parts.quiet_results import replay


class QuietPatchTest(unittest.TestCase):
    def test_texture_constant(self):
        image = np.full((47, 63, 3), 80, np.uint8)
        x = texture(image)
        np.testing.assert_allclose(x[..., 0], 0)
        np.testing.assert_allclose(x[..., 1], np.log1p(80))

    def test_no_candidate(self):
        image = np.zeros((47, 63, 3), np.uint8)
        center = texture(image)
        features, mask = propose(
            image, (center, np.ones_like(center), torch.nn.Linear(6, 1))
        )
        self.assertEqual(features, [0] * 4)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertFalse(mask.any())

    def test_scoring_independent_of_ground_truth(self):
        for hit in [0, 99]:
            rows = {"a": {"b": (100, 50, 10000)}}
            records = {
                "a": ([[1, 1, 1, 0.4]], {"b": [4, 0.75, 0.75, 0.4, 100, hit, 101]})
            }
            self.assertEqual(replay(rows, records, True)["a"]["b"], (100, hit, 101))
            self.assertEqual(rows["a"]["b"][2], 10000)

    def test_validation_tie_and_small_warning(self):
        rows = {"a": {"b": (100, 50, 10000), "c": (100, 30, 9999)}}
        records = {"a": ([[4, 1, 1, 0.4]], {"b": [4, 1, 1, 0.4, 100, 99, 101]})}
        self.assertEqual(replay(rows, records, False), rows)
        records["a"][1].clear()
        with self.assertRaises(ValueError):
            replay(rows, records, False)
