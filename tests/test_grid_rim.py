import unittest

import numpy as np

from normal_parts.grid_rim import clip, end_mask
from normal_parts.grid_rim_results import extend


class GridRim(unittest.TestCase):
    def test_clip(self):
        xy = [np.array([8, 45, 82])] * 2
        im = np.zeros((90, 90, 3), "B")
        im[xy[0], :] = 200
        im[:, xy[1]] = 200
        mask = np.ones((180, 180), "B")
        result = clip(im, xy, (52, 30), mask)
        self.assertTrue(result[60, 104])
        self.assertFalse(result[60, 80])
        self.assertFalse(result[90, 104])
        self.assertEqual(result.sum(), 74**2)

    def test_project(self):
        body = np.zeros((57, 57), bool)
        body[24:33, 17:39] = True
        mask = end_mask(body, 0, np.eye(2, 3), (114, 114))
        self.assertTrue(mask[56, 34])
        self.assertFalse(mask[56, 60])

    def test_replay(self):
        base = {"k": (10, [[5, 18]])}
        rec = {"limits": [5, 8, 0.1], "images": {"k": [2, 0.2, 10, [[5, 18], [5, 10]]]}}
        self.assertEqual(extend(base, rec)["k"][1][-1], [5, 10])
        self.assertEqual(extend({"k": (10, [[3, 12]])}, rec)["k"][1][-1], [3, 12])
        for i, v in enumerate([3, 0.08, 12, [[5, 18], [6, 10]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
        rec["images"]["k"] = [0, 4, 10, [[0, 0], [6, 8]]]
        self.assertEqual(extend({"k": (10, [[0, 0]])}, rec)["k"][1][-1], [6, 8])
