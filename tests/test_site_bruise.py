import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_bruise import calibrate, complete, distress, learn, predict
from normal_parts.site_bruise_results import apply


class SurfaceTests(unittest.TestCase):
    def test_confidence(self):
        points = np.array([[30, 40, 2], [5, 5, -4.0]])
        normal = np.ones((1, 48, 48), "f")
        limits = calibrate(normal[None], points[None])
        self.assertEqual(limits, (2, 1))

        def mask(field, guard=True):
            return predict(field, points, 24, (80, 70), limits, guard)

        self.assertFalse(mask(normal).any())
        field = normal * -2
        field[0, 20:29, 20:29] = 4
        field[0, 1:8, 1:8] = 9
        m = mask(field)
        self.assertTrue(m[40, 30])
        self.assertFalse(m[20, 10])
        points[0, 2] = 1
        self.assertFalse(mask(field).any())
        np.testing.assert_array_equal(m, mask(field, False))

    def test_scale_unavailable(self):
        with patch("normal_parts.site_bruise.learn_landmarks", return_value=object()):
            inspect = learn([], [], 42)
            self.assertFalse(inspect([np.ones((4, 5, 3))])[0].any())

    def test_deterministic(self):
        im = np.full((64, 64, 3), 128, "B")
        a, b = [distress(im, np.random.default_rng(42)) for _ in range(2)]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertTrue(a[1].any())
        self.assertTrue((a[0] != im).any())

    def test_empty_only(self):
        seen = []

        def inspect(x):
            seen.extend(x)
            return [np.ones((2, 2), bool)]

        masks = [np.ones((2, 2), bool), np.zeros((2, 2), bool)]
        for active in (False, True):
            out = complete(inspect, [1, 2], masks, material_route=active)
            self.assertIs(out[0], masks[0])
            self.assertEqual(out[1].any(), active)
        self.assertEqual(seen, [2])

    def test_counts(self):
        raw = {"a": [4, 3, 6]}
        guard = {"a": [4, 1, 1]}
        prior = {"a": [4, 0, 0]}
        self.assertEqual(apply(prior, [raw, guard]), guard)
        self.assertEqual(apply(raw, [raw, guard]), raw)
        for bad in ({}, {"a": [4, 4, 5]}, {"a": [3, 1, 2]}):
            with self.assertRaises(ValueError):
                apply(prior, [raw, bad])
