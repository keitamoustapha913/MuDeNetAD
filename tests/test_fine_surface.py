import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.fine_surface import (
    FineSurface,
    TurnSurface,
    consistent_regions,
    damage,
    input_planes,
)
from normal_parts.fine_surface_results import LEVELS, evaluate, rotated


class FineTest(unittest.TestCase):
    def test_constant(self):
        image = np.full((64, 64, 3), 71, np.uint8)
        out = input_planes(image)
        self.assertTrue((out[:, :, 0] == 71).all())
        self.assertTrue((out[:, :, 1:] == 128).all())
        edited, mask = damage(image, np.random.default_rng(42))
        self.assertTrue(mask.any())
        self.assertTrue((image != edited).any())
        self.assertTrue((image == 71).all())

    def test_region_requires_agreement(self):
        strong = np.float32([[2, 1, -1, 3], [-1, -1, -1, -1]])
        weak = np.float32([[1, 1, -1, -1], [-1, -1, -1, -1]])
        field = consistent_regions([strong, strong, strong, weak])
        np.testing.assert_array_equal(field, [[2, 2, 0, 0], [0, 0, 0, 0]])
        self.assertFalse(consistent_regions([-strong.clip(0)] * 4).any())

    def test_turns_restore_rectangular_location(self):
        image = np.zeros((8, 14, 3), np.uint8)
        image[1, 6] = 255
        model = FineSurface(image, Mock(), {})
        model.net.raw.side_effect = lambda x: x[:, :, 0].astype(float) - 100
        surface = TurnSurface(model, {"low": [154], "high": [155]})
        masks = surface.masks(image)
        np.testing.assert_array_equal(masks["low"], image[:, :, 0] > 0)
        self.assertFalse(masks["high"].any())

    def setUp(self):
        self.base = {"a": [10, 0, 0], "b": [10, 3, 7]}
        self.data = {
            "limits": {q: [i] * 3 for i, q in enumerate(LEVELS)},
            "images": {k: [10, {"0.9": [4, 6]}] for k in self.base},
        }

    def test_preserve_existing(self):
        variants = evaluate(self.base, self.data)
        self.assertEqual(variants["0.9"], {"a": [10, 4, 6], "b": [10, 3, 7]})
        self.assertEqual(variants["1.0"], self.base)
        self.assertEqual(self.base["a"], [10, 0, 0])

    def test_coverage(self):
        del self.data["images"]["b"]
        with self.assertRaises(ValueError):
            evaluate(self.base, self.data)
        with self.assertRaises(ValueError):
            rotated({"active": True, "images": self.base}, self.data)

    def test_nested(self):
        self.data["images"]["b"][1]["1.0"] = [1, 1]
        with self.assertRaises(ValueError):
            evaluate(self.base, self.data)

    def test_calibration(self):
        with self.assertRaises(ValueError):
            evaluate(self.base, self.data, turns=True)
        self.data["limits"]["0.98"][0] = float("nan")
        with self.assertRaises(ValueError):
            evaluate(self.base, self.data)
