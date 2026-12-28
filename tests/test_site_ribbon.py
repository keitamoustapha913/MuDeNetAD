import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_ribbon as ribbon
from normal_parts.site_sweep import Sweep, reference


class RibbonTests(unittest.TestCase):
    def setUp(self):
        self.ends = np.zeros((4, 48, 48), "f")
        self.ends[:, 23:26, 8:40] = 128
        self.ref = reference(self.ends)

    def test_target_begins_at_displacement(self):
        samples, masks = ribbon.practice(self.ends, self.ref, 42, 20)
        self.assertFalse(masks[:, :, 0].any())
        self.assertTrue(masks[:, 8, -1].all())
        self.assertTrue((masks.sum((1, 2)) > 0).all())
        self.assertTrue(np.all(samples[:, 8, 0] == 128))
        self.assertTrue(np.all((masks.sum(1) > 3).any(1)))

    def test_held_out_shape_has_different_path(self):
        a, b = ribbon.practice(self.ends, self.ref, 5, 12)
        c, d = ribbon.practice(self.ends, self.ref, 5, 12, smooth=True)
        self.assertFalse(np.array_equal(a, c))
        self.assertFalse(np.array_equal(b, d))
        np.testing.assert_array_equal(b.any(1), d.any(1))

    def test_projection_only_inside_strip(self):
        state = torch.get_rng_state()
        net = ribbon.fit(self.ends, self.ref, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        mask = ribbon.outline(net, self.ends[0])
        self.assertTrue(np.isfinite(mask).all())
        self.assertEqual(np.count_nonzero(mask), 16 * 32)
        self.assertTrue(mask[16:32, 8:40].all())

    def test_live_detector_uses_learned_outline(self):
        model = Sweep((), (), self.ref, 1, torch.nn.Identity())
        mask = np.zeros((48, 48), "f")
        mask[20:30, 10:22] = 1
        with (
            patch(
                "normal_parts.site_sweep.views",
                return_value=([self.ends[0]], [np.eye(2, 3)]),
            ),
            patch("normal_parts.site_sweep.consensus", return_value=np.array([2.0])),
            patch("normal_parts.site_ribbon.outline", return_value=mask),
        ):
            np.testing.assert_array_equal(model.refine(mask, mask < 0), mask > 0)

    def test_compare_includes_suppressed_proposals(self):
        from normal_parts.site_ribbon_results import compare

        a = {"learned": {"a": [10, 5, 10], "b": [10, 10, 10]}}
        b = {"learned": {"a": [10, 9, 10], "b": [10, 4, 10]}}
        self.assertEqual(compare(a, b), (2, 75, 65, 1))
        with self.assertRaises(ValueError):
            compare(a, {"learned": {"a": [10, 5, 10]}})
