import unittest

import numpy as np

from normal_parts.site_color_extent import ColorExtent, core, extend


class ColorExtentTest(unittest.TestCase):
    def test_only_connected_positive_evidence_extends_the_strongest_region(self):
        field = np.zeros((60, 80), "f")
        field[10:20, 10:20] = 3
        field[10:20, 20:40] = 0.1
        field[10:15, 60:65] = 4
        seed = core(field)
        self.assertEqual(seed.sum(), 100)
        expected = np.zeros_like(seed)
        expected[10:20, 10:40] = True
        np.testing.assert_array_equal(extend(field, seed), expected)

    def test_prior_is_preserved_at_validation_limit(self):
        image = np.zeros((16, 16, 3), "B")
        prior = np.eye(16, dtype=bool)
        model = ColorExtent(np.full((64,) * 3, 3.0), 256)
        self.assertIs(model.predict(image, prior), prior)
        model.limit -= 1
        self.assertTrue(model.predict(image, prior).all())

    def test_no_strong_region(self):
        field = np.ones((24, 24), "f")
        self.assertFalse(extend(field, core(field)).any())
        self.assertIsNone(ColorExtent.learn([field], [], 42))
