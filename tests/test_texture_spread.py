import unittest

import numpy as np

from normal_parts.texture_spread import adjacent, positions, simulate, texture
from normal_parts.texture_spread_results import extend


class TextureSpread(unittest.TestCase):
    def test_find_only_adjacent_roles_in_both_orientations(self):
        labels = np.zeros((32, 52), int)
        labels[:, :12] = 1
        labels[:, 16:34] = 2
        labels[:, 34:] = 3
        for x in (labels, np.rot90(labels)):
            self.assertEqual(adjacent(x), [(2, 3)])
            pos = positions(x, (2, 3))
            for mask, d in pos:
                self.assertEqual(len(d), mask.sum())
                self.assertAlmostEqual(d.min(), 0)
                self.assertAlmostEqual(d.max(), 1)
            q = np.tile((x == 3).astype("f"), (8, 1, 1))
            a, y = simulate(q, pos, 42)
            self.assertTrue(np.all(np.isfinite(a)))
            self.assertEqual(set(y), {0, 1, 2})
            self.assertTrue((a[y == 1, 6] == 0).all())
            np.testing.assert_array_equal(a, simulate(q, pos, 42)[0])

    def test_texture_keeps_working_grid(self):
        f = texture(np.full((80, 120, 3), 100, np.uint8), (20, 30))
        self.assertEqual(f.shape, (20, 30, 13))
        self.assertLess(float(f[:, :, 5:].max()), 0.001)

    def test_expand_partial_mask_and_retain_broader_warning(self):
        record = {
            "areas": [40, 80],
            "roles": [1, 2],
            "limits": [0.2, 0.2],
            "images": {"a": [50, [0.1, 0.1, 0.8], [[46, 60], [45, 55]]]},
        }

        def final(area):
            return extend({"a": (50, [[20, area]])}, record)["a"][1][-1]

        self.assertEqual(final(30), [45, 55])
        self.assertEqual(final(80), [20, 80])
        record["images"]["a"][2][-1] = [45, 61]
        with self.assertRaises(ValueError):
            final(30)
