import unittest
from unittest.mock import patch

import numpy as np
import torch

from composition_review import CompositionReview, EdgeCompositionReview
from divider_edges import (
    EdgeReview,
    bounds,
    fit_edges,
    outline,
    width_weight,
    with_width,
)
from divider_edges_check import held_error


class EdgeTests(unittest.TestCase):
    def test_edge_review_is_opt_in(self):
        self.assertIs(EdgeCompositionReview.divider_type, EdgeReview)
        self.assertIsNot(CompositionReview.divider_type, EdgeReview)

    def test_isolated_bright_distractor(self):
        profiles = np.array([[[0, 0.81, 0.1, 0.7, 1, 0.8, 0]]], dtype="f")
        np.testing.assert_array_equal(bounds(profiles, np.array([0.5])), [[[3, 6]]])

    def test_width_calibration(self):
        x = np.array([0.0, -2.0, 1.0, 3.0])
        for a in [-0.5, 0.2, 0.7, 1.3]:
            self.assertAlmostEqual(width_weight(x, x * a), np.clip(a, 0, 1))
        self.assertEqual(width_weight(x * 0, x), 0)
        edges = np.array([[[2.0, 4.0], [1.0, 6.0]]])
        fixed = np.array([[[4.0], [3.0]]])
        np.testing.assert_allclose(with_width(edges, fixed, 1.0), edges)
        np.testing.assert_allclose(with_width(edges, fixed, 0.0), [[[1, 5], [2, 5]]])

    def test_masked_inputs_are_excluded(self):
        rng = np.random.default_rng(42)
        shifts = rng.integers(-3, 4, (50, 1, 1, 1))
        samples = np.exp(-(((np.arange(33) - 16 - shifts) / 3) ** 2)).astype("f")
        data = np.tile(samples, (1, 4, 4, 1))
        original = torch.get_rng_state()
        predict, weight, options, levels, alpha = fit_edges(data[:30], data[30:40], 7)
        self.assertTrue(torch.equal(original, torch.get_rng_state()))
        weak = np.array([True, False, True, False])
        view = data[-1].copy()
        expected = predict(view, weak)
        view[weak] = 0
        np.testing.assert_array_equal(expected, predict(view, weak))
        metrics = held_error(data[:30], data[40:], levels, options, weight, alpha)
        self.assertLess(metrics[0][4], metrics[0][0])
        self.assertLess(metrics[0][4], metrics[0][5])

    def test_both_axes_and_invalid_intervals(self):
        regions = [(0, slice(0, 10), slice(0, 10)), (1, slice(0, 10), slice(0, 10))]
        intervals = np.tile([[2.0, 5.0]], (2, 4, 1))
        weak = np.ones(2, bool)
        result = outline((10, 10), regions, weak, intervals)
        self.assertEqual(int(result.sum()), 51)
        intervals[1] = 0
        self.assertIsNone(outline((10, 10), regions, weak, intervals))

    def test_keep_non_divider_prior(self):
        image = np.zeros((10, 10, 3), np.uint8)
        prior = np.eye(10, dtype=bool)
        model = EdgeReview([], 0, [], None)
        with patch.object(
            model, "locate", return_value=(np.array([True]), prior.T[::-1])
        ):
            self.assertIs(model.predict(image, prior), prior)
