import unittest
from unittest.mock import patch

import numpy as np

from travel_planes import Hull, Planes, learn, support


class PlaneTest(unittest.TestCase):
    def test_distance_is_bounded_for_every_observed_point(self):
        rng = np.random.default_rng(42)
        ref = rng.random((8, 100, 2), dtype="f")
        pos = ref * 0.65 + 0.1
        for seed in [42, 7]:
            w = learn(pos, ref, seed, steps=10)
            limits, gaps = support(pos, w)
            np.testing.assert_allclose(np.linalg.norm(w, axis=0), 1, atol=1e-6)
            self.assertTrue(((pos @ w) <= limits + 1e-6).all())
            self.assertTrue((gaps >= 0).all())
        with self.assertRaises(ValueError):
            Planes(1, 42)

    def test_gap_compares_different_photos(self):
        pos = np.array([[[1.0, 0.0], [0.99, 0.0]], [[0.8, 0.0], [0.5, 0.0]]])
        limits, gaps = support(pos, np.eye(2))
        np.testing.assert_allclose(limits, [1, 0])
        np.testing.assert_allclose(gaps, [0.2, 0])

    def test_expansion_stays_in_silhouette(self):
        hull = Hull(np.eye(2), np.array([0.5, 0.5]), np.array([0.05, 0.15]), 0.1)
        mask = np.zeros((30, 30), bool)
        mask[4:26, 4:26] = True
        with patch("travel_planes.interior", return_value=mask):
            fields = hull.maps(np.zeros((*mask.shape, 3), "B"))
        for m in fields.values():
            self.assertFalse((m & ~mask).any())
            self.assertFalse((fields["tight"] & ~m).any())
        self.assertGreater(fields["radius"].sum(), fields["half"].sum())
