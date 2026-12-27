import unittest

import numpy as np

from normal_parts.trellis import register
from normal_parts.trellis_results import replay


class SeparatorTests(unittest.TestCase):
    def test_translation_without_corners(self):
        image = np.random.default_rng(42).integers(256, size=(128, 128), dtype=np.uint8)
        shifted = np.roll(image, (3, -4), axis=(0, 1))
        np.testing.assert_allclose(
            register(image, shifted, None), [[1, 0, -4], [0, 1, 3]]
        )

    def setUp(self):
        self.rows = {"a": {"x": [10, 1, 2], "y": [0, 0, 0]}, "b": {}}
        self.data = {
            "a": {
                "active": {"full": 1},
                "strips": 1,
                "positions": 2,
                "images": {"x": [10, {"full": [9, 11]}], "y": [0, {}]},
            },
            "b": None,
        }

    def test_replacement_is_local(self):
        out = replay(self.rows, self.data)
        self.assertEqual(out["a"]["x"], [10, 9, 11])
        self.assertEqual(out["a"]["y"], [0, 0, 0])
        self.assertEqual(replay(self.rows, self.data, "empty"), self.rows)
        self.assertEqual(self.rows["a"]["x"], [10, 1, 2])

    def test_missing_photo(self):
        del self.data["a"]["images"]["y"]
        with self.assertRaises(ValueError):
            replay(self.rows, self.data)

    def test_invalid_overlap(self):
        self.data["a"]["images"]["x"][1]["full"] = [11, 11]
        with self.assertRaises(ValueError):
            replay(self.rows, self.data)
