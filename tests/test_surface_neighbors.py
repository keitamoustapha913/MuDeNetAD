import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from surface_neighbors import candidates, distance


class SurfaceTests(unittest.TestCase):
    def test_constant_surface_has_no_response(self):
        image = np.full((96, 96, 3), 113, np.uint8)
        np.testing.assert_allclose(distance(image, 7), 0, atol=1e-12)

    def test_ring_excludes_center_and_uses_color_covariance(self):
        image = np.full((96, 96, 3), 90, np.uint8)
        image[45:52, 45:52, 0] += 30
        self.assertAlmostEqual(distance(image, 7)[48, 48], 10)
        ramp = np.tile(np.arange(96, dtype=np.uint8), (96, 1))
        a = np.repeat(ramp[..., None], 3, axis=-1)
        b = a.copy()
        a[45:52, 45:52] += 20
        b[45:52, 45:52, 0] += 20
        self.assertGreater(distance(b, 7)[48, 48], distance(a, 7)[48, 48])

    def test_centers_map_back_to_the_input_image(self):
        crop = np.full((96, 96, 3), 60, np.uint8)
        crop[43:50, 49:56] += 45
        with patch(
            "surface_neighbors.crops", return_value=[(np.array([100, 150]), crop)]
        ):
            points = dict(candidates(None, SimpleNamespace(scale=48)))
        self.assertEqual(points["7"][0][:2], (148, 104))
