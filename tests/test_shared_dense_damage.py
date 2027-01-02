import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_dense_damage import adapt, roughen, sample_crops
from normal_parts.shared_dense_items import choose_weight, compare, peaks
from normal_parts.shared_dense_transfer import metrics, outline, sources


class DenseTests(unittest.TestCase):
    def test_duplicates_cannot_leak_target(self):
        with self.assertRaises(ValueError):
            sources([Path("a"), Path("b/../a")], Path("a"), 42)

    def test_source_excludes_target(self):
        roots = [Path("a"), Path("b"), Path("c")]
        with (
            patch.object(
                Path, "glob", autospec=True, side_effect=lambda r, p: [r / "x.png"]
            ),
            patch(
                "normal_parts.shared_dense_transfer.read",
                side_effect=lambda p: p.parent,
            ),
            patch(
                "normal_parts.shared_dense_transfer.sample_crops",
                side_effect=lambda images, seed: list(images),
            ),
            patch(
                "normal_parts.shared_dense_transfer.fit",
                side_effect=lambda crops, seed: crops,
            ),
        ):
            self.assertEqual(sources(roots, roots[1], 42), [roots[0], roots[2]])

    def test_generation_is_deterministic(self):
        im = np.full((120, 150, 3), 117, "B")
        crops = sample_crops([im], 42)
        self.assertEqual(len(crops), 4)
        self.assertEqual(crops[0].shape, (80, 80, 3))
        first = roughen(crops[0], np.random.default_rng(42))
        second = roughen(crops[0], np.random.default_rng(42))
        self.assertGreater(first[1].sum(), 0)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_adaptation_keeps_frozen_weights(self):
        net = torch.nn.Sequential(
            torch.nn.Conv2d(9, 16, 5, 2, 2), torch.nn.SiLU(), torch.nn.Conv2d(16, 1, 1)
        )
        original = net[0].weight.detach().clone()
        other = adapt(net, [np.full((80, 80, 3), 88, "B")], 42, steps=1)
        self.assertTrue(torch.equal(original, net[0].weight))
        self.assertFalse(torch.equal(original, other[0].weight))

    def test_keep_only_components_with_strong_peak(self):
        field = np.zeros((10, 15))
        field[2:4, 3:7] = 1
        field[3, 3] = 3
        field[7, 9] = 2
        mask = outline(field, 2, field.shape)
        self.assertEqual(mask.sum(), 8)
        self.assertFalse(mask[7, 9])
        self.assertFalse(outline(field, 3, field.shape).any())

    def test_count_false_pixels_and_misses(self):
        field = np.array([[4.0, 0.0], [0.0, 0.0]])
        t = field > 0
        lines = metrics([field, field, field], [t, ~t, np.zeros_like(t)], 2)
        self.assertEqual(lines, "peaks 1 hits 1 alarms 1 mean 50.000 pooled 28.571")

    def test_centering_excludes_validation(self):
        healthy = np.zeros((2, 40, 40))
        healthy[:, 20, 20] = [10, 12]
        clean = healthy[:1].copy()
        changed = clean.copy()
        changed[0, 25, 25] = 5
        truth = np.zeros((1, 80, 80))
        truth[0, 50, 50] = 1
        raw, adjusted = compare("case", healthy, clean, {"slit": (changed, truth)}, 1)
        self.assertIn("accepted 0", raw)
        self.assertIn("accepted 1", adjusted)
        self.assertIn("limit 2.0000", adjusted)
        self.assertEqual(peaks(clean)[0][0], 10)

    def test_select_least_correction_needed_on_practice_examples(self):
        healthy = np.zeros((2, 40, 40))
        healthy[:, 20, 20] = 10
        edited = healthy[:1].copy()
        edited[:, 25, 25] = 5.5
        truth = np.zeros((1, 80, 80))
        truth[0, 50, 50] = 1
        self.assertAlmostEqual(choose_weight(healthy, 1, (edited, truth)), 0.5)
        self.assertEqual(choose_weight(healthy, 1, (edited, truth * 0)), 0)
