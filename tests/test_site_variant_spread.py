import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_variant_spread import VariantSpread, nearest, solid_region


class VariantSpreadTests(unittest.TestCase):
    def test_ignore_thin_lines_and_bridge_holes(self):
        image = np.zeros((20, 30), bool)
        image[1, :] = True
        self.assertFalse(solid_region(image).any())
        image[6:16, 8:21] = True
        expected = image.copy()
        expected[1] = False
        image[9:12, 10:15] = False
        np.testing.assert_array_equal(solid_region(image), expected)
        np.testing.assert_array_equal(solid_region(np.rot90(image)), np.rot90(expected))

    def test_nearest_appearance_is_order_independent(self):
        references = np.array([[[0, 0, 20]], [[10, 100, 10]]], "f")
        images = np.array([[[10, 97, 9]], [[0, 1, 19]]], "B")
        np.testing.assert_array_equal(nearest(images, references), [1, 0])
        np.testing.assert_array_equal(nearest(images, references[::-1]), [0, 1])

    def test_decline_if_one_variant_or_no_variation(self):
        for n in (1, 2):
            detector = SimpleNamespace(avg=np.ones((n, 40, 40, 3), "f"))
            self.assertIsNone(VariantSpread.learn(detector, [], [None], 42))

    def test_restore_translation_and_preserve_prior_and_validation_limit(self):
        model = VariantSpread(None, None, None, None, None, 9)
        region = np.zeros((8, 8), bool)
        region[2:5, 3:6] = True
        empty = np.zeros((32, 32), bool)
        with patch.object(
            model, "candidate", return_value=(region, (2, -1))
        ) as predict:
            self.assertIs(model.predict(None, empty), empty)
            model.limit = 8
            result = model.predict(None, empty)
            expected = empty.copy()
            expected[9:21, 10:22] = True
            np.testing.assert_array_equal(result, expected)
            self.assertIs(model.predict(None, result), result)
            self.assertEqual(predict.call_count, 2)
