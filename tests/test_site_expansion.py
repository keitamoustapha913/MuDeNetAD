import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_expansion import Expansion, excess
from normal_parts.site_expansion_check import resize_support


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.b = SimpleNamespace(
            orient=lambda im: im,
            heights=np.array([20, 40]),
            width=4,
            depth=16,
            cut=1,
            response=None,
            axis=0,
            pitch=10,
        )
        self.image = np.zeros((60, 100, 3), "B")
        self.empty = np.zeros(self.image.shape[:2], bool)

    def test_select_nearest_size(self):
        self.assertEqual(excess(self.b.heights, 38), -2)
        self.assertEqual(excess(self.b.heights, 24), 4)

    @patch("normal_parts.site_expansion.ends")
    def test_calibration_and_clipping(self, ends):
        ends.return_value = [(3, 0, 9, 23), (82, 5, 11, 40)]
        model = Expansion.learn(self.b, [self.image])
        self.assertEqual(model.limit, 3)
        self.assertFalse(model.predict(self.b, self.image, self.empty).any())
        ends.return_value = [(3, 0, 9, 24), (82, 5, 11, 39)]
        target = self.empty.copy()
        target[:26, :12] = True
        np.testing.assert_array_equal(
            model.predict(self.b, self.image, self.empty), target
        )
        self.assertIs(model.predict(self.b, self.image, target), target)
        ends.return_value = []
        self.assertIsNone(Expansion.learn(self.b, [self.image]))
        self.assertIs(model.predict(self.b, self.image, self.empty), self.empty)

    def test_resize_does_not_change_other_side(self):
        self.image[20:40] = 200
        warped = resize_support(self.image, self.b, (20, 20, 10, 20), 0, 6)
        np.testing.assert_array_equal(warped[:, 30:], self.image[:, 30:])
        self.assertGreater(warped.sum(), self.image.sum())
