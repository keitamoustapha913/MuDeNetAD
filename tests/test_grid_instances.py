import unittest

import numpy as np

from normal_parts.grid_instances import align, lattice, sections, stamp, strength
from normal_parts.grid_instances_results import extend


class GridInstances(unittest.TestCase):
    def test_find_dimensions_and_absent_partition(self):
        im = np.full((150, 210, 3), 20, np.uint8)
        im[:, [15, 75, 135, 195]] = 160
        im[[15, 75, 135]] = 160
        xy = lattice(im, 15, 20)
        cells, walls = sections(im, xy)
        self.assertEqual((len(cells), len(walls)), (6, 7))
        self.assertTrue(all(strength(im.min(2), w) == 160 for w in walls))
        im[16:75, 75] = 20
        self.assertEqual(sum(strength(im.min(2), w) < 80 for w in walls), 1)
        self.assertIsNone(lattice(im * 0, 15, 20))

    def test_center_and_orient_without_a_fixed_position(self):
        im = np.zeros((56, 60, 3), np.uint8)
        im[20:25, 22:42, 2] = 230
        im[22, 6:22] = 180
        a = align(im)
        self.assertGreater(a[28, 43].mean(), a[28, 13].mean())
        m = stamp(a.max(2) > 100, 3, 7)
        self.assertEqual(m.shape, im.shape[:2])
        self.assertTrue(m[7, 3])

    def test_preserve_unwarned_and_validate_union(self):
        base = {"a": (6, [[1, 4]]), "b": (0, [[0, 0]])}
        opts = [[0, 0], [0, 0], [2, 4], [4, 7]]
        record = {
            "examples": 8,
            "axes": [[10, 50, 90], [10, 50, 90]],
            "limits": [10, 80, 40],
            "images": {"a": [6, opts]},
        }
        out = extend(base, record)
        self.assertEqual(out["a"][1][1], [1, 4])
        self.assertEqual(out["a"][1][-1], [4, 7])
        self.assertEqual(out["b"][1][-1], [0, 0])
        opts[-1] = [4, 5]
        with self.assertRaises(ValueError):
            extend(base, record)
