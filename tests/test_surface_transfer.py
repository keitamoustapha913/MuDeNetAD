import unittest

import numpy as np

from normal_parts.site_curved import simulate
from surface_transfer import examples, mark
from surface_transfer_report import audit


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.tiles = np.random.default_rng(42).integers(
            0, 255, (24, 48, 48, 3), dtype="B"
        )

    def test_matched_damage_shapes(self):
        a, b = self.tiles[:2]
        x, m = mark(a, b, np.random.default_rng(3), "dent")
        y, n = mark(a, b, np.random.default_rng(3), "transfer")
        np.testing.assert_array_equal(m, n)
        self.assertTrue(((0 <= m) & (m <= 1)).all())
        self.assertTrue((x != y).any())
        for tile in (x, y):
            np.testing.assert_array_equal(tile[m == 0], a[m == 0])

    def test_keep_original_marks_and_unaltered_tiles(self):
        owners = np.arange(len(self.tiles)) // 2
        rng = np.random.default_rng(7)
        control = [simulate(t, rng) for t in self.tiles]
        for mode in ("dent", "transfer"):
            changes = 0
            for i, ((x, m), (y, n)) in enumerate(
                zip(control, examples(self.tiles, owners, 7, mode), strict=True)
            ):
                if not i % 2 or not m.any():
                    np.testing.assert_array_equal(x, y)
                    np.testing.assert_array_equal(m, n)
                else:
                    changes += int((x != y).any())
            self.assertGreater(changes, 0)

    def test_replay_guards_and_rank(self):
        expected = {"a": 3, "b": 0}
        a = [0.6, [3, 2, 2]]
        b = [0.4, [0, 0, 0]]
        control = ["demo", 7, [16, 12, 8, [0.4, 0.5], {"a": [None, a], "b": [None, b]}]]
        data = [
            "demo",
            7,
            [
                16,
                ["curve", "dent", "transfer"],
                [0.5] * 3,
                {"a": [a] * 3, "b": [b] * 3},
            ],
        ]
        rows = list(audit(data, expected, control))
        self.assertEqual(rows[1][2:], (1, 0, {"a": 80.0}, {"a": 0}))
        data[2][-1]["a"][0] = [0.7, [3, 2, 2]]
        with self.assertRaises(ValueError):
            list(audit(data, expected, control))
