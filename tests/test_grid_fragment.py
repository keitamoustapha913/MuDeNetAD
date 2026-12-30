import unittest

import numpy as np

from normal_parts.grid_fragment import (
    decoder_windows,
    extract,
    partition,
    prototypes,
    search,
)
from normal_parts.grid_fragment_results import extend


class GridFragment(unittest.TestCase):
    def test_missing_end(self):
        body = np.array([[False, True, True, True, False]])
        tip = np.array([[False, False, False, False, True]])
        for side, missing in [(1, [1]), (-1, [3, 4])]:
            visible, region = partition(body, tip, side, 2)
            np.testing.assert_array_equal(np.flatnonzero(region), missing)
            self.assertFalse((visible & region).any())
            self.assertTrue(visible[0, 2])

    def test_decoder_follows_template(self):
        body = np.zeros((57, 57), bool)
        body[10:20, 6:26] = True
        tip = np.zeros_like(body)
        tip[14:16, 26:45] = True
        rows, cols, target, valid = decoder_windows(body, tip)
        self.assertEqual(
            (rows, cols, target), (slice(7, 23), slice(2, 30), slice(2, 45))
        )
        self.assertTrue(valid[15, 39])
        self.assertFalse(valid[9, 39])

    def test_empty(self):
        im = np.zeros((57, 57, 3), "B")
        self.assertIsNone(extract(im, (0, 0, 57, 57)))
        self.assertIsNone(prototypes(im))

    def test_synthetic_break(self):
        im = np.full((57, 57, 3), 30, "B")
        im[24:33, 17:39] = [10, 184, 220]
        im[27:30, 39:54] = 100
        model = prototypes(im)
        broken = im.copy()
        broken[:, 29:] = 30
        xy = [np.array([5, 52])] * 2
        found = search([im, broken], xy, model)
        self.assertEqual(list(found), [1])
        self.assertEqual(found[1][2][0], -1)
        self.assertGreater(found[1][0], 0.1)

    def test_replay(self):
        base = {"k": (10, [[0, 0]])}
        rec = {
            "examples": 10,
            "limit": 0.08,
            "images": {"k": [0.25, 1, 20, 10, [[0, 9], [6, 9], [8, 11]]]},
        }
        self.assertEqual(extend(base, rec)["k"][1][-1], [6, 9])
        self.assertEqual(extend(base, None)["k"][1], [[0, 0]] * 4)
        for i, v in enumerate([0.08, 0, -1, 50, [[0, 9], [6, 9], [12, 11]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
