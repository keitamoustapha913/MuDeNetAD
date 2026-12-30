import unittest

import numpy as np
import torch

from normal_parts.extent_sets import crops
from normal_parts.length_completion import contexts, groups, learn, samples
from normal_parts.length_completion_results import compare


class TestLengthCompletion(unittest.TestCase):
    def test_mask_removes_only_one_copy(self):
        x, y = contexts([1, 0, 1], 3)
        self.assertEqual(x.tolist(), [[1, 1, 0], [0, 2, 0], [1, 1, 0]])
        self.assertEqual(y.tolist(), [1, 0, 1])

    def test_learns_multiple_valid_inventories_without_position(self):
        sets = [[0, 0, 1], [2, 3, 3]] * 20
        net, n, stable = learn(sets, 4, 42)
        self.assertEqual((n, stable), (3, 40))
        for row in ([0, 1, 0], [3, 3, 2]):
            x, y = contexts(row, 4)
            self.assertEqual(net(x).argmax(1).tolist(), y.tolist())
        x, _ = contexts([0, 0, 0], 4)
        self.assertEqual(net(x).argmax(1).tolist(), [1] * 3)

    def test_no_stable_count(self):
        self.assertIsNone(learn([[0], [0, 1], [0, 1, 2]] * 15, 3, 7))
        self.assertIsNone(learn([], 3, 7))

    def test_orientation_and_level_duplicates(self):
        r = np.array(
            [[100, 20, 110, 60, i * np.pi, t] for i, t in enumerate((80, 100, 120))]
        )
        sizes = np.array([100, 150])
        self.assertFalse(groups(r[:2], sizes))
        items = groups(r, sizes)
        self.assertEqual(len(items), 1)
        image = np.zeros((140, 220, 3), "B")
        image[50:70, 60:160] = 180
        v = crops(image, r, 100)
        patch = samples(image, v, items, 20)
        self.assertEqual(tuple(patch.shape), (6, 1, 13, 48))
        self.assertGreater(patch.mean(), samples(image, v, items, 20, 1.36).mean())
        torch.testing.assert_close(patch[0], patch[1].flip((1, 2)))

    def test_acceptance_and_guard(self):
        base = {"a": (7, [[0, 0]]), "b": (7, [[3, 4]])}
        fit = {
            "count": 3,
            "stable": 19,
            "limits": [5, 1, 2],
            "images": {k: [[5, 1.1, 3], 7, [[1, 5], [6, 7]]] for k in base},
        }
        record = {"sizes": [100, 130, 160], "width": 20, "total": 20, "42": fit}
        rows = compare(base, record, 42)
        self.assertEqual(
            rows["a"][1], [[0, 0], [0, 0], [6, 7], [1, 5], [6, 7], [6, 7], [6, 7]]
        )
        self.assertEqual(rows["b"][1], [[3, 4]] * 7)
        fit["images"]["a"][0][2] = np.nan
        with self.assertRaises(ValueError):
            compare(base, record, 42)
