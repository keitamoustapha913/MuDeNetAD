import unittest
from pathlib import Path

import torch

from normal_parts.shared_patch_counter import detector, examples, learn, resize, run


class CounterTests(unittest.TestCase):
    def test_scanner_matches_individual_patches(self):
        rng = torch.Generator().manual_seed(7)
        data = torch.rand(12, 121, generator=rng)
        model = learn([(data, data.flip(0), data[0])], 42, 3)
        for k in (7, 9, 11, 15):
            pattern = torch.randn(1, 1, k, k, generator=rng)
            image = torch.rand(2, 1, k + 1, k + 2, generator=rng)
            direct = detector(model, pattern)(image)
            cropped = resize(image[:, :, 1:, 2:]).flatten(1)
            key = resize(pattern).flatten().expand(2, -1)
            expected = model(torch.cat([cropped, key], dim=1))
            torch.testing.assert_close(
                direct[:, :, 1, 2], expected, atol=2e-6, rtol=1e-5
            )

    def test_paired_scan_matches_centered_products_and_rejects_brightness_shift(self):
        rng = torch.Generator().manual_seed(7)
        data = torch.rand(12, 121, generator=rng)
        model = learn([(data, data.flip(0), data[0])], 42, 3, interaction=True)
        pattern = torch.randn(1, 1, 15, 15, generator=rng) / 15
        scan = detector(model, pattern)
        patches = torch.rand(4, 1, 15, 15, generator=rng)
        centered = resize(patches).flatten(1)
        centered -= centered.mean(1, keepdim=True)
        key = resize(pattern).flatten()
        expected = model(torch.cat([centered, centered * key * 11], 1))
        torch.testing.assert_close(
            scan(patches).flatten(1), expected, atol=2e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            scan(patches + 0.2), scan(patches), atol=2e-6, rtol=1e-5
        )

    def test_examples_follow_discovered_count(self):
        x = torch.rand(3, 1, 96, 128)
        pattern = torch.randn(1, 1, 7, 7)
        pos, neg, key = examples(x, pattern, 4)
        self.assertEqual(pos.shape, (12, 121))
        self.assertEqual(neg.shape, (51, 121))
        self.assertEqual(key.shape, (121,))

    def test_distinct_roots(self):
        with self.assertRaises(ValueError):
            next(run([Path(".")] * 5))
