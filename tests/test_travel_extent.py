import unittest
from unittest.mock import patch

import numpy as np

from travel_extent import Extent, extreme_points, fit, score
from travel_extent_audit import verify


class ExtentTest(unittest.TestCase):
    def test_vertices_control_all_samples(self):
        points = np.random.default_rng(42).random((10, 100, 2), dtype="f")
        net = fit(points, points, 42, steps=10)
        self.assertAlmostEqual(
            float(score(net, points).min()),
            float(score(net, extreme_points(points)).min()),
            places=5,
        )

    def test_expansion_cannot_remove_area(self):
        rng = np.random.default_rng(7)
        points = rng.random((10, 100, 2), dtype="f") * 0.6
        net = fit(points, points, 42, steps=10)
        extent = Extent(
            net,
            float(score(net, points).min()),
            points.min((0, 1)),
            points.max((0, 1)),
            0.05,
        )
        mask = np.zeros((32, 42), bool)
        mask[3:28, 6:32] = True
        with patch("travel_extent.interior", return_value=mask):
            fields = extent.maps(np.zeros((*mask.shape, 3), "B"))
        for small, big in [("range", "padded"), ("learned", "expanded")]:
            self.assertFalse((fields[small] & ~fields[big]).any())
            self.assertFalse((fields[big] & ~mask).any())

    def test_rejects_changed_gate(self):
        a = {"p": {"42": [0.1, [], {"key": 1}]}}
        b = {"p": {"42": [0.2, [], {"key": 1}]}}
        with self.assertRaises(ValueError):
            verify(a, b, 42)
