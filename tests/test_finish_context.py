import unittest

import numpy as np

from normal_parts.finish_context import condition, moments, profile, relative
from normal_parts.finish_context_check import outline
from normal_parts.finish_context_probe import probe
from normal_parts.finish_context_results import replay


class ContextTest(unittest.TestCase):
    def test_learn_reference(self):
        points = np.array([[-1, -1, -1, 0, 1], [1, 1, 1, 4, 5]], dtype="f")
        table = profile(np.repeat(points, 500, axis=0))
        result = relative(points, table)
        np.testing.assert_array_equal(result[:, :3], points[:, :3])
        self.assertLess(abs(result[:, 3:]).max(), 0.1)
        self.assertTrue(np.all(np.isfinite(table)))
        self.assertEqual(probe(points, table, []), [1.0])

    def test_moments_transfer_without_color(self):
        points = np.array([[0, 0, 0, -1, 2], [0, 0, 0, 1, -2]], dtype="f")
        table = moments(points)
        unchanged = table.copy()
        context = condition(points, table)
        np.testing.assert_allclose(context[:, :3], [[1, 2, -1], [1, 2, -1]], atol=1e-5)
        np.testing.assert_array_equal(table, unchanged)
        np.testing.assert_allclose(context[:, 3:], points[:, 3:])
        self.assertTrue(np.isfinite(probe(points, table, [])).all())

    def test_both_calibration_sets(self):
        z = np.full((50, 50), -1, dtype="f")
        z[10:30, 10:30] = 2
        for a, b in [(2, 1), (1, 2)]:
            self.assertFalse(outline(z, a, b, (200, 200)).any())
        self.assertTrue(outline(z, 1, 1, (200, 200))[80, 80])

    def test_preserve_nonempty(self):
        d = {"product": {"test": {"a": [7, [[4, 5]]], "b": [5, [[4, 6]]]}}}
        prev = {"product": {"a": [7, 0, 1], "b": [5, 0, 0]}}
        self.assertEqual(
            replay(d, 0, prev)["product"], {"a": [7, 0, 1], "b": [5, 4, 6]}
        )
        prev["product"]["b"][0] = 2
        with self.assertRaises(ValueError):
            replay(d, 0, prev)
