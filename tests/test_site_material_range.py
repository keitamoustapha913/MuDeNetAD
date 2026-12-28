import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_material_range import MaterialRange, intrusion, relative


class MaterialTests(unittest.TestCase):
    def test_relative_minimum_ignores_uniform_scaling(self):
        x = np.array([[1.0, 4.0], [3.0, 5.0]])
        np.testing.assert_allclose(relative(x), relative(x * [2, 3]))
        self.assertTrue(np.isfinite(relative(x * 0)).all())

    def test_spare_landmark_excluded(self):
        im = np.zeros((80, 80, 3), "uint8")
        im[8:16, 8:16, 2] = 255
        im[60:80, 60:80, 2] = 255
        stable = np.ones((20, 20), bool)
        i, d = intrusion(
            im, np.array([[40, 40, 1], [10, 10, 1], [70, 70, -1]]), stable, 120, 10
        )
        self.assertEqual((i, len(d)), (1, 4))
        self.assertFalse(
            intrusion(im, np.array([[10, 10, 1], [70, 70, -1]]), ~stable, 120, 10)[
                1
            ].size
        )

    @patch("normal_parts.site_material_range.probabilities")
    def test_preserve_when_material_missing(self, predict):
        m = np.ones((8, 8), bool)
        ref = SimpleNamespace(masks=[m], model=None)
        review = MaterialRange(ref, [], None)
        predict.return_value = np.zeros((8, 8, 2))
        self.assertIs(review.options(None, m)[-1], m)

    def test_no_model(self):
        self.assertIsNone(MaterialRange.learn(None, None, None, None))
