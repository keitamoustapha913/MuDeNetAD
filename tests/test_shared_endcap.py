import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import shared_endcap as ends


class EndcapTest(unittest.TestCase):
    def setUp(self):
        self.row = ends.End(
            np.array([60.0, 70.0]), np.eye(2), np.ones((2, 10, 8)), 0.3, 0.5
        )
        self.ref = np.zeros((1, 2, 10, 8))
        self.empty = np.zeros((140, 180), bool)

    def test_constant_surface_cancels(self):
        grid = ends.grid(80, 20)
        np.testing.assert_allclose(grid[1].sum((1, 2)), 0, atol=2e-7)
        x = np.ones((3, 80, 80), "f")
        self.assertEqual(list(ends.peaks(x, x, grid)), [])

    def test_uniform_strip_is_not_a_textured_shaft(self):
        gray = np.zeros((150, 240), "B")
        gray[66:85, 85:165] = 180
        lines = [(np.array([125.0, 75.0]), np.eye(2))]
        depth = np.full(gray.shape, 55)
        points = np.array([[5.0, 10.0]])
        self.assertEqual(list(ends.extract(gray, lines, depth, points, 33, 115, 7)), [])
        gray[66:85, 85:165:2] = 110
        self.assertTrue(list(ends.extract(gray, lines, depth, points, 33, 115, 7)))
        depth[:] = 0
        self.assertFalse(list(ends.extract(gray, lines, depth, points, 33, 115, 7)))

    def test_spectrum_discounts_continuing_texture(self):
        wave = np.sin(np.arange(32) * 2 * np.pi * 7 / 32)
        tile = np.tile(wave, (49, 1)).astype("f")
        a, b = [ends.describe(self.row.center, np.eye(2), tile, k) for k in (7, 2)]
        self.assertGreater(a.periodicity, b.periodicity)
        np.testing.assert_allclose(ends.scores(self.row, self.ref), [1, 0.3, 0.15])
        np.testing.assert_array_equal(
            ends.scores(self.row, self.row.appearance[None]), 0
        )

    def test_rectangle_follows_orientation(self):
        a = ends.outline(self.empty.shape, self.row)
        self.row.axes = np.array([[0, 1], [-1, 0]])
        b = ends.outline(self.empty.shape, self.row)
        self.assertEqual(a.sum(), b.sum())
        self.assertTrue(a[93, 60])
        self.assertFalse(b[93, 60])

    def test_only_replaces_overlapping_warnings(self):
        model = ends.Endcap(None, None, self.ref, np.zeros(3))
        with patch.object(ends, "candidates", return_value=[self.row]):
            m = model.options(None, self.empty)["complete"]
            self.assertTrue(m.any())
            prior = self.empty.copy()
            prior[0, 0] = True
            self.assertIs(model.options(None, prior)["complete"], prior)
            prior[60:82, 45:75] = True
            np.testing.assert_array_equal(model.options(None, prior)["complete"], m)
            model.limits = ends.scores(self.row, self.ref)
            self.assertIs(model.options(None, prior)["complete"], prior)

    def test_requires_calibration_and_examples(self):
        model = SimpleNamespace(
            model=SimpleNamespace(width=33, lengths=[115, 166]), band=7
        )
        self.assertIsNone(ends.Endcap.learn(None, [1], [2]))
        with patch.object(ends, "candidates", return_value=[self.row]):
            self.assertIsNone(ends.Endcap.learn(model, [1], [2]))
            self.assertIsNone(ends.Endcap.learn(model, [1] * 10, []))
