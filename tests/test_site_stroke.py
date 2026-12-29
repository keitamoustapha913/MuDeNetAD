import unittest

import numpy as np
import torch

from normal_parts.site_stroke import Stroke, cores, fit, peaks, synth


class StrokeTests(unittest.TestCase):
    def test_insertions_preserve_clean_images_and_repeat(self):
        image = np.full((80, 80, 3), 120, "B")
        parts = [(np.ones((10, 10), bool), 1)]
        a = synth([image], parts, 5, n=12)
        self.assertTrue(torch.equal(a, synth([image], parts, 5, n=12)))
        self.assertTrue((image == 120).all())
        self.assertTrue((a[:, 3].amax((1, 2)) > 0).all())
        state = torch.random.get_rng_state()
        first = fit(a, 5, steps=2)
        second = fit(a, 5, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for x, y in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_select_only_connected_positive_pixels_in_calibrated_region(self):
        core = np.ones((40, 50), bool)
        core[:, 30:] = False
        z = np.full(core.shape, -2, "f")
        z[5:10, 5:10] = 5
        z[10:20, 6] = 1
        z[22:25, 10:14] = 1
        z[:, 35:] = 9
        model = Stroke(None, [core], np.array([3.0]))
        expected = np.zeros_like(core)
        expected[5:10, 5:10] = True
        expected[10:20, 6] = True
        np.testing.assert_array_equal(model.segment(z, core.shape), expected)
        model.limits = peaks(z, [core])
        self.assertFalse(model.segment(z, core.shape).any())
        self.assertIs(model.predict(None, expected), expected)

    def test_skip_small_or_empty_regions(self):
        images = np.zeros((2, 140, 140, 3), "B")
        self.assertIsNone(Stroke.learn([], images, images, 5))
        tiny = np.zeros((70, 70), bool)
        tiny[20:23, 30:33] = True
        self.assertEqual(list(cores([(tiny, 0)], tiny.shape)), [])
        self.assertIsNone(
            Stroke.learn([(np.ones_like(tiny), 0)], images[:, :80], images, 5)
        )
