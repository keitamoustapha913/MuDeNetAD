import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_dense_detail import count_only
from normal_parts.shared_dense_objects import (
    Proposal,
    choose,
    detect,
    fit,
    layout,
    objects,
    outlines,
)


def repeated():
    x = np.zeros((12, 12, 24, 3), "f")
    for i in range(len(x)):
        for j in (3, 15):
            x[i, 3:7, j + i % 3 : j + i % 3 + 3, 0] = 1
    return x


class DenseObjectTests(unittest.TestCase):
    def test_components_and_dust(self):
        for x in repeated():
            mask = x[:, :, 0] > 0
            mask[0, 0] = 1
            points, sizes, _, _ = objects(mask)
            np.testing.assert_array_equal(sizes, [12, 12])
            self.assertAlmostEqual(points[1, 0] - points[0, 0], 12)

    def test_reject_constant_or_unstable_channels(self):
        self.assertIsNone(choose(np.zeros((10, 6, 6, 1), "f"), 6))
        x = repeated()
        x[8:] = 0
        self.assertIsNone(choose(x, 8))

    def test_consistency_prioritized_over_higher_count(self):
        stable = Proposal(1, 1, 0.1, 2, 10, 5)
        noisy = Proposal(2, 1, 0.1, 3, 9, 4)
        with patch(
            "normal_parts.shared_dense_objects.proposals", return_value=[noisy, stable]
        ):
            self.assertEqual(choose(np.zeros(15), 10), stable)

    def test_missing_and_excess_use_healthy_limits_only(self):
        x = repeated()
        query = x[:2].copy()
        query[0, :, :12] = 0
        query[1, 8:10, 16:19, 0] = 1
        images = list(x[8:]) + list(query)
        proposal, pred, similar = detect(x[:8], images, 4, None)
        self.assertEqual(proposal.count, 2)
        self.assertTrue(similar)
        self.assertFalse(pred[:4].any())
        self.assertTrue(pred[4, :, :10].all())
        self.assertFalse(pred[4, :, 14:].any())
        np.testing.assert_array_equal(
            pred[5], (query[1, :, :, 0] > 0) & (np.arange(24) >= 12)
        )

    def test_merged_oversize_object_can_escape_counting(self):
        x = repeated()[:, :, :, 0] > 0
        x[-1, 3:7, 3:10] = True
        ids, ratios = layout(x, 10, 2)
        self.assertFalse(count_only(x[-1:], ids, 2).any())
        self.assertTrue(outlines(x, ids, ratios, 11)[-1].any())

    def test_color_learning_repeats_and_preserves_rng(self):
        x = repeated()
        state = torch.get_rng_state()
        a = fit(x, 42, 3)
        b = fit(x, 42, 3)
        torch.testing.assert_close(torch.get_rng_state(), state)
        torch.testing.assert_close(a(torch.from_numpy(x)), b(torch.from_numpy(x)))

    def test_refine_requires_original_count_without_test_examples(self):
        from normal_parts.shared_dense_refine import refine

        data = repeated()
        proposal, healthy, similar = detect(data[:8], list(data[8:]), 4, None)
        self.assertTrue(similar)
        self.assertEqual(len(healthy), 4)
        im = (data * 255).astype("B")
        self.assertIsNotNone(refine(None, im, 8, proposal.count))
        self.assertIsNone(refine(None, im, 8, 3))

    def test_contrast_ignores_neutral_colors(self):
        from normal_parts.shared_dense_refine import Contrast

        model = Contrast(torch.nn.Identity())
        x = torch.tensor([[0.3, 0.3, 0.3], [0.4, 0.3, 0.2]])
        self.assertAlmostEqual(float(model(x)[0, 0]), 0, places=6)
        self.assertGreater(float(model(x)[1, 0]), 0.1)

    def test_inference_does_not_depend_on_other_test_photos(self):
        from normal_parts.shared_dense_refine import Occupancy

        healthy = (repeated() * 255).astype("B")
        model = Occupancy.learn(None, healthy, 8, 2)
        query = healthy[:2].copy()
        query[0, :, :12] = 0
        combined = model.predict(query)
        np.testing.assert_array_equal(combined[:1], model.predict(query[:1]))
        self.assertTrue(combined[0].any())
        self.assertFalse(combined[1].any())
