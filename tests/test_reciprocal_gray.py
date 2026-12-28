import unittest

import numpy as np
import torch

from normal_parts import reciprocal_gray as gray


class GrayTest(unittest.TestCase):
    def test_longest_span_ignores_larger_compact_region(self):
        image = np.zeros((30, 60), bool)
        image[1:20, :20] = True
        image[25, 10:55] = True
        fraction, mask = gray.longest(image)
        self.assertEqual(fraction, 0.75)
        self.assertEqual(mask.sum(), 45)
        self.assertEqual(gray.longest(~np.ones_like(image))[0], 0)

    def test_fit_does_not_consume_random_state(self):
        rows = np.zeros((20, 40, 4), "f")
        rows[1::2] = 1
        state = torch.get_rng_state()
        net = gray.fit(rows, 42, steps=50)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(net.mask(rows)[:, 0], np.arange(len(rows)) % 2)

    def test_unfamiliar_uses_training_only(self):
        colors = np.array(
            [[1, 0, 0], [1, 0.02, 0], [-1, 0, 0], [1, 0, 0], [0, 1, 0]], "f"
        )
        expected = gray.unfamiliar(colors, 3)
        self.assertTrue(expected[-1])
        self.assertFalse(expected[-2])
        np.testing.assert_array_equal(
            gray.unfamiliar(np.vstack([colors, colors[-1]]), 3)[:-1], expected
        )

    def test_grayscale_input_cannot_see_hue(self):
        # Both combinations produce intensity 150 in OpenCV.
        a = np.full((24, 80, 3), [0, 255, 0], np.uint8)
        b = np.full_like(a, 150)
        np.testing.assert_array_equal(gray.features(a), gray.features(b))

    def test_alternate_color_and_missing_connection(self):
        train = np.zeros((8, 44, 100, 3), np.uint8)
        train[:, 18:26, :, 1] = 255
        test = np.zeros_like(train[:3])
        test[0, 18:26] = 210
        test[2] = test[0]
        gaps = np.ones((13, 6, 12), bool)
        colors = np.zeros((13, 3), "f")
        colors[:10, 1] = 1
        eligible = np.array([True, True, False])
        for axis in (0, 1):

            def orient(a, axis=axis):
                return a.swapaxes(1, 2) if axis else a

            results = gray.compare(
                orient(train),
                orient(train[:2]),
                orient(test),
                gaps,
                axis,
                colors,
                eligible,
                42,
            )
            self.assertIn("neural", results)
            self.assertEqual(list(results["neural"]), [0])
            mask = results["neural"][0]
            self.assertEqual(mask.shape, orient(test).shape[1:3])
            self.assertTrue((mask.T if axis else mask)[21, 50])
