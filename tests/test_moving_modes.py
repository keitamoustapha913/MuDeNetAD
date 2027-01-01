import unittest

import numpy as np

from moving_modes import classify, modes, outline
from moving_modes_filter import similarity
from moving_modes_report import filtered


class MobileTests(unittest.TestCase):
    def test_support(self):
        rows = [[(None, 40, 9), (None, 70, 7)] for _ in range(5)]
        rows[0] += [(None, 110, 5)] * 30
        np.testing.assert_array_equal(modes(rows, 10), [40, 70])
        self.assertIsNone(modes([], 10))
        np.testing.assert_array_equal(
            classify(
                [(None, 39, 9), (None, 70, 40), (None, 90, 7)], np.array([40, 70]), 10
            ),
            [1, 0, 0],
        )

    def test_ends(self):
        parts = [
            (None, 70, 8, np.array([50, y]), np.array([1, 0]), None) for y in [10, 30]
        ]

        def draw(labels):
            return outline(
                (50, 100),
                parts,
                labels,
                np.array([1, 1]),
                np.array([40, 70]),
                np.array([8, 8]),
            )

        self.assertFalse(draw([0, 2]).any())
        self.assertFalse(draw([1, 2]).any())
        self.assertTrue(draw([2, 2])[10, 70])
        self.assertFalse(draw([2, 2])[10, 30])

    def test_template(self):
        t = np.arange(24 * 64).reshape(24, 64)
        np.testing.assert_allclose(
            similarity(np.stack([t + 5, -t, t * 0]), t), [1, -1, 0]
        )

    def test_replay(self):
        records = list(filtered())
        self.assertEqual(len(records), 14)
        for _, mode, alarms, metrics in records:
            if mode == "exchange":
                self.assertEqual(alarms, 0)
                self.assertGreater(metrics[0], 52)
