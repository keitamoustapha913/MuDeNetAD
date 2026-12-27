import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.glint import Glint, encode, fields, patches
from normal_parts.glint_controls import variants


class TestGlint(unittest.TestCase):
    def test_patch_direction(self):
        im = np.zeros((80, 80, 3), np.uint8)
        im[:, 40] = 200
        x = patches(im, np.array([[40, 40]]), np.array([[0, 1]]))
        self.assertEqual(x.shape, (1, 9, 13, 3))
        self.assertTrue((x[:, :, 6] > 0).all())
        self.assertTrue((x[:, :, 0] == 0).all())
        self.assertEqual(encode(x).shape, (1, 123))

    def test_intervention(self):
        im = np.full((2, 80, 80, 3), 90, np.uint8)
        a, b, c, d = variants(im, 173)
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        np.testing.assert_array_equal(b[:, 4], d[:, 4])
        np.testing.assert_array_equal(c[:, 4], d[:, 4])
        np.testing.assert_array_equal(np.sort(c, axis=1), np.sort(d, axis=1))
        self.assertTrue((d[:, 4, 6].mean(1) > a[:, 4, 6].mean(1)).all())

    def test_agreement(self):
        z = np.array([[[1, 0, 4]], [[0, 5, 3]]])
        with patch("normal_parts.glint.response", return_value=z):
            f = fields(None, None)
            np.testing.assert_array_equal(f["shared"], [[0, 0, 3]])

    def test_constant_surface(self):
        im = np.full((2, 80, 80, 3), 90, np.uint8)
        self.assertIsNone(Glint.learn(im, im))
        with self.assertRaises(ValueError):
            Glint.learn(im, im, (42, 42))
