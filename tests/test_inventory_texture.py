import unittest

import numpy as np

from normal_parts.inventory_texture import unexplained
from normal_parts.inventory_texture_results import SOURCES, compare


class TestTexture(unittest.TestCase):
    def test_exclude_explained_and_exterior(self):
        image = np.zeros((80, 80), np.uint8)
        image[2:10] = 255
        image[30:40, 30:40] = 200
        image[60:64, 60:64] = 90
        inside = np.ones_like(image, bool)
        inside[:10] = False
        score, mask = unexplained(image, inside, image == 200, 80, 5)
        self.assertEqual(score, 16)
        np.testing.assert_array_equal(mask, image == 90)
        self.assertEqual(unexplained(image, inside, image == 200, 90, 5)[0], 0)

    def test_compare(self):
        prior = {"x": [5, 1, 2]}
        record = {
            "limits": {**dict.fromkeys(SOURCES, 2), "cutoffs": [1, 2]},
            "images": {"x": [5, {"rank_0": [2, 3], "rank_0_closed": [1, 1]}]},
        }
        rows = compare(prior, record)
        self.assertEqual(rows["larger_rank_0"]["x"], [5, 2, 3])
        self.assertEqual(rows["fallback_rank_0"], prior)
        del record["images"]["x"][1]["rank_0_closed"]
        with self.assertRaises(ValueError):
            compare(prior, record)

    def test_texture_only_on_empty_prediction(self):
        from unittest.mock import Mock

        from normal_parts.texture_inspector import TextureInspector

        prior, texture = Mock(), Mock()
        inspector = TextureInspector(prior, texture)
        previous = np.eye(2, dtype=bool)
        prior.predict.return_value = previous
        self.assertIs(inspector.predict(None), previous)
        texture.masks.assert_not_called()
        prior.predict.return_value = np.zeros_like(previous)
        texture.masks.return_value = {"neural_0": ~previous, "rank_0": previous}
        np.testing.assert_array_equal(inspector.predict(None), ~previous)
