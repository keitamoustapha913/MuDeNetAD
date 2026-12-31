import unittest

import numpy as np

from normal_parts import item_indent as ii


class IndentTests(unittest.TestCase):
    def test_seed_and_input(self):
        tile = np.full((96, 96, 3), 170, "B")
        a, y = ii.indent(tile, np.random.default_rng(42))
        b, z = ii.indent(tile, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(y, z)
        self.assertTrue((tile == 170).all())
        self.assertEqual(a.dtype, tile.dtype)
        self.assertEqual(y.shape, tile.shape[:2])
        self.assertTrue((a[y > 0] != 170).any())

    def test_local_changes(self):
        rng = np.random.default_rng(7)
        tile = rng.integers(0, 256, (96, 96, 3), dtype="B")
        for _ in range(10):
            a, y = ii.indent(tile, rng)
            self.assertTrue(0 < y.sum() < y.size / 2)
            self.assertTrue(np.isin(y, [0, 1]).all())
            np.testing.assert_array_equal(a[0, 0], tile[0, 0])

    def test_existing_prediction(self):
        old = np.eye(2, dtype=bool)
        self.assertIs(ii.predict(None, old, [None]), old)

    def test_no_evidence_or_invalid_frame(self):
        scores = np.zeros((2, 1, 48, 48), "f")
        scores[1] = 5
        frames = np.zeros((2, 1, 2, 3), "f")
        frames[1] = np.nan
        for mask in ii.masks(scores, frames, 0, (48, 48)):
            self.assertFalse(mask.any())

    def test_replay(self):
        from normal_parts.item_indent_results import combine

        items = {"a": (5, [[0, 0], [0, 0]]), "b": (5, [[0, 0], [0, 2]])}
        record = [[-1.0], {"a": [5, 4, 6], "b": [5, 3, 3]}]
        out = combine(items, record)
        self.assertEqual(out["a"][1][-1], [4, 6])
        self.assertEqual(out["b"][1][-1], [0, 2])
        for bad in ([5, 7, 9], [5, 4, 3], [6, 4, 4], [5, 0, 0]):
            record[1]["a"] = bad
            with self.assertRaises(ValueError):
                combine(items, record)

    def test_sensitivity(self):
        from normal_parts.item_indent_control import summary

        def fields(v):
            return np.broadcast_to(
                np.float32(v)[:, None, None, None], (len(v), 1, 12, 12)
            ).copy()

        report = summary(fields([3, 5]), fields([1, 4, 2]), fields([3, 4]))
        self.assertEqual(report["healthy_above"], 0)
        self.assertEqual(report["healthy_above_second"], 2)
        self.assertEqual(report["train_above"], 1)
        with self.assertRaises(ValueError):
            summary(fields([0]), fields([1]), fields([2]))
