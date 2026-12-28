import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_span_count as count


class SpanCountTests(unittest.TestCase):
    def test_limit_protects_validation_and_weak_true_parts(self):
        self.assertEqual(count.limit([[4, 5], [2, 5]]), 5)
        self.assertEqual(count.limit([[6, 8], [1, 2]]), 6)

    def test_rank_is_independent_of_candidate_and_view_order(self):
        class Read(torch.nn.Module):
            def forward(self, x):
                return x[:, :, 0, 0]

        values = np.array([3, 10, 4, 17, 7], dtype="B")
        observations = [(np.roll(values, k)[:, None, None], None) for k in range(4)]
        _, pair = count.rank(Read(), observations)
        np.testing.assert_allclose(pair, np.array([7, 10]) / 128 - 1)

    def test_fit_is_repeatable_and_preserves_rng(self):
        data = np.random.default_rng(42).integers(256, size=(8, 5, 25, 53), dtype="B")
        state = torch.get_rng_state()
        a, b = [count.fit(data, 7, steps=3) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_threshold_equality_preserves_previous_mask(self):
        with (
            patch.object(count, "views", return_value=[]),
            patch.object(count, "rank", return_value=(None, [1, 2])),
        ):
            self.assertIsNone(count.SpanCount(None, 1).surplus(None, None))
