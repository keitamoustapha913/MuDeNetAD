import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_endpoint_circle as circle


class FullCircleTest(unittest.TestCase):
    def test_direction_evidence_can_reverse_an_endpoint_only_choice(self):
        logits = np.array([[0, 3], [3, 0]])
        response = np.array([[[0, 2], [1, 0]], [[0, 1], [2, 0]]])
        grid = np.array([[10, 11], [20, 21]])
        ends, axes = circle.choose(response, grid, logits, 0)
        np.testing.assert_array_equal(ends, [1, 0])
        np.testing.assert_array_equal(axes, [10, 21])
        ends, axes = circle.choose(response, grid, logits)
        np.testing.assert_array_equal(ends, [0, 1])
        np.testing.assert_array_equal(axes, [11, 20])

    def test_measure_uses_full_circle_and_retains_anchor_order(self):
        image = np.zeros((120, 120, 3), "B")
        grid = np.zeros((3, 49, 106, 2))
        grid[:2, 24, 5] = [[60, 60], [50, 50]]

        def direction(_):
            output = torch.zeros(2, 120, 1)
            output[0, 60] = output[1, 90] = 3
            return output

        def endpoint(x):
            output = torch.zeros(len(x), 1, 106)
            output[:, :, 35] = 2
            return output

        ends, selected = circle.measure(image, (None, None, grid), 10, direction, endpoint)
        tips = selected[np.arange(2), 24, ends]
        np.testing.assert_allclose(tips, [[30, 60], [50, 20]], atol=1e-5)

    def test_requires_a_second_anchor_in_the_healthy_range(self):
        def record(second):
            return np.array([3, second, -1]), np.array([53, 90]), None

        review = circle.calibrated([record(1.7), record(0.9)], np.array([58, 88]))
        with patch.object(circle.site_endpoint_search, "review", return_value="ok") as run:
            self.assertIsNone(review(None, record(0.89), None, None, None, None))
            run.assert_not_called()
            self.assertEqual(review(None, record(0.9), None, None, None, None), "ok")
            self.assertIs(run.call_args.kwargs["measure_fn"], circle.measure)
            self.assertEqual(run.call_args.kwargs["limit"], 5)
