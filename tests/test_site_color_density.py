import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_color_density import UnseenColor, histogram, indices, outline
from normal_parts.site_inventory import Inventory


class ColorDensityTests(unittest.TestCase):
    def test_histogram_and_index_agree(self):
        image = np.uint8([[[0, 0, 0], [7, 7, 7], [8, 0, 0], [255, 255, 255]]])
        np.testing.assert_array_equal(indices(image), [[0, 0, 1024, 32767]])
        counts = histogram([image])
        self.assertEqual(counts.sum(), 4)
        self.assertEqual(counts[0], 2)

    def test_grow_only_connected_warning(self):
        field = np.zeros((12, 12), "f")
        field[0, 0] = 11
        field[1:4, 1] = 4
        field[9:, 9:] = 7
        self.assertEqual(outline(field, 10).sum(), 4)

    def test_validation_margin_and_preserve_inventory(self):
        im = np.zeros((30, 30, 3), "B")
        v = im.copy()
        v[12:14, 12:14] = 255
        model = UnseenColor.learn([im], [v])
        empty = np.zeros(im.shape[:2], bool)
        self.assertIs(model.predict(v, empty), empty)
        v[12:15, 12:15] = 255
        pred = model.predict(v, empty)
        self.assertTrue(pred[13, 13])
        self.assertIs(model.predict(im, pred), pred)

    def test_cannot_enable_a_declined_inventory(self):
        with (
            patch.object(Inventory, "_discover", return_value=None),
            patch.object(UnseenColor, "learn") as fit,
        ):
            self.assertIsNone(Inventory.learn(None, None, 42, unseen=True))
            fit.assert_not_called()
