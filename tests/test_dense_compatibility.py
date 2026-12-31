import unittest

import numpy as np
import torch

from dense_compatibility import Compatibility, calibrated, cells, neighborhood


class CompatibilityTest(unittest.TestCase):
    def test_target_is_excluded_and_edges_do_not_wrap(self):
        x = torch.zeros(1, 13, 13, 1)
        x[0, 6, 6] = 1
        context = neighborhood(x)
        self.assertEqual(context[0, 6, 6].sum(), 0)
        self.assertEqual(context.sum(), 8)
        x.zero_()
        x[0, 0, 0] = 1
        self.assertEqual(neighborhood(x)[0, -2, 0].sum(), 0)

    def test_unseen_position_compatible_change_breaks_neighborhood(self):
        rng = np.random.default_rng(42)
        samples = np.repeat([-1.0, 1.0], 64)
        x = np.broadcast_to(samples[:, None, None, None], (128, 13, 13, 1)).copy()
        x += rng.normal(0, 0.01, x.shape)
        q = x[:8].copy()
        q[:, 6, 6] *= -1
        state = torch.get_rng_state()
        conditional = Compatibility.fit(x, 7, True, steps=100)
        control = Compatibility.fit(x, 7, False, steps=100)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        delta = conditional.maps(q)[:, 6, 6] - conditional.maps(x[:8])[:, 6, 6]
        ordinary = control.maps(q)[:, 6, 6] - control.maps(x[:8])[:, 6, 6]
        self.assertGreater(delta.mean(), 2)
        self.assertGreater(delta.mean(), ordinary.mean() + 1)

    def test_no_alarm_on_identical_images(self):
        x = np.stack([cells(np.full((144, 216, 3), 45, "B"))] * 4)
        self.assertEqual(x.shape, (4, 12, 18, 8))
        model = Compatibility.fit(x, 42, steps=2)
        val = model.maps(x)
        fields, threshold = calibrated(val, val)
        self.assertTrue(np.isfinite(fields).all())
        self.assertFalse((fields > threshold).any())
