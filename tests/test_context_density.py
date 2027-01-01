import unittest

import numpy as np
import torch

from context_density import ContextDensity, fit, observe, project, select
from context_density_audit import records, supplement


class ContextTests(unittest.TestCase):
    def test_constant_region_scales_are_finite(self):
        image = np.zeros((80, 120, 3), np.uint8)
        image[:, 60:] = 150
        x = observe(image)[None].repeat(4, 1, 1, 1)
        local = ContextDensity(x, True)
        shared = ContextDensity(x, False)
        torch.testing.assert_close(local.normalize(x), torch.zeros_like(x))
        self.assertGreater(shared.normalize(x).abs().max(), 0)
        self.assertTrue(torch.isfinite(local(x)).all())

    def test_connected_growth_keeps_only_seeded_area(self):
        field = np.array([[6.0, 3.0, 0.0, 4.0], [0.0, 0.0, 0.0, 4.0]])
        mask = select(field, 5, 2)
        np.testing.assert_array_equal(mask, [[True, True, False, False], [False] * 4])
        self.assertFalse(select(field, 6, 2).any())
        self.assertEqual(project(mask, (8, 16)).sum(), 32)

    def test_seed_reproduces_without_changing_caller_state(self):
        x = torch.randn(5, 6, 7, 10)
        state = torch.get_rng_state()
        first = fit(x, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(first(x), fit(x, 42, steps=2)(x))

    def test_fill_only_empty_predictions(self):
        previous = {"a": [10, 2, 5], "b": [1, 0, 0]}
        extra = {"a": [10, 3, 6], "b": [1, 1, 2]}
        self.assertEqual(
            supplement(previous, extra), {"a": previous["a"], "b": extra["b"]}
        )
        with self.assertRaises(ValueError):
            records([], {"bags": {}})
