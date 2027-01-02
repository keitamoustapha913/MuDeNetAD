import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_mobile_damage as damage


class DamageTests(unittest.TestCase):
    def test_synthetic_labels_require_visible_change(self):
        parts = torch.ones(8, 9, 9)
        changed, target = damage.erase(parts)
        self.assertTrue(target.any())
        self.assertTrue(torch.equal(target, (changed - parts).abs() > 0.2))
        self.assertTrue(torch.all(parts == 1))

    def test_turns_restore_original_position(self):
        class Echo(torch.nn.Module):
            def forward(self, data):
                return torch.cat([data.mean((1, 2))[:, None], data.flatten(1)], 1)

        patches = np.zeros((2, 3, 7, 7), "B")
        patches[:, :, 1, 3] = 255
        scores, maps = damage.predict(Echo(), patches)
        np.testing.assert_array_equal(maps, patches > 0)
        self.assertTrue((scores < 0).all())

    def test_skip_missing_and_tied_matches(self):
        row = [[1, 1, -1], [4, 4, 0.9], [7, 7, 0.8]]
        masks = np.ones((3, 3, 3), bool)
        result = damage.local((9, 9), row, [4, 3, 2], masks, 2)
        self.assertEqual(result.sum(), 9)
        self.assertTrue(result[3:6, 3:6].all())

    def test_limits_exclude_test_images(self):
        search = Mock(count=1, template=np.zeros((3, 3)))
        images = np.zeros((4, 5, 5), "B")
        search.observe.return_value = (np.tile([2, 2, 0.8], (4, 2, 1)), None)
        scores = np.array([[3], [1], [2], [4]])
        masks = np.arange(9).reshape(1, 1, 3, 3) < scores[:, :, None, None]
        with (
            patch.object(damage, "train") as fit,
            patch.object(damage, "predict", return_value=(scores, masks)),
        ):
            rows = list(damage.warnings(search, images, 1, 1, 42))
        self.assertEqual(fit.call_args.args[0].shape, (1, 2, 3, 3))
        self.assertEqual(
            [[m.sum() for m in row] for row in rows], [[0, 2, 0], [4, 4, 4]]
        )

    def test_fill_preserves_prior_and_replace_falls_back(self):
        prior = np.eye(3, dtype=bool)
        empty = np.zeros_like(prior)
        options = damage.variants(prior, empty, empty, ~prior)
        np.testing.assert_array_equal(options["fill"], prior)
        np.testing.assert_array_equal(options["replace"], ~prior)
        self.assertIs(damage.variants(prior, empty, empty, empty)["replace"], prior)
        self.assertIs(damage.variants(empty, empty, empty, prior)["fill"], prior)
