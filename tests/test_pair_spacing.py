import unittest

import numpy as np

from normal_parts.pair_spacing import fragment, localize, spacing
from normal_parts.pair_spacing_results import extend


class PairSpacing(unittest.TestCase):
    def setUp(self):
        self.boxes = [((50, 80), (50, 40), 0), ((250, 80), (50, 40), 0)]

    def test_detached_fragment_needs_complete_connection(self):
        im = np.zeros((160, 320, 3), np.uint8)
        im[45:50, 140:170, 2] = 200
        self.assertIsNone(fragment(im, self.boxes))
        im[70:75, 40:260, 2] = 200
        m = fragment(im, self.boxes)
        self.assertEqual(m.sum(), 150)
        self.assertFalse(m[72, 160])

    def test_spacing_requires_both_rows(self):
        view = np.zeros((100, 64))
        view[32:47, 40:56] = 200
        params = [15.5, 9.0, 20, 59]
        self.assertEqual(spacing((view, 40), params, 140), 0)
        view[53:68, 40:56] = 200
        self.assertEqual(spacing((view, 40), params, 140), 7)

    def test_boundary_and_cutoffs(self):
        self.assertIsNone(localize((self.boxes, [2, 3], None), [3, 20]))
        _, m = localize((self.boxes, [2, 4], None), [3, 20])
        self.assertTrue(m[160, 500])
        self.assertFalse(m[160, 100])

    def test_replay(self):
        r = {
            "limits": [3, 20],
            "limit": 141,
            "layout": [15.5, 9, 20, 59],
            "images": {"k": [[1, 50], 230, 199, 200]},
        }
        base = {"k": (230, [[100, 900]])}
        self.assertEqual(
            extend(base, r)["k"][1], [[100, 900], [100, 900], [199, 200], [199, 200]]
        )
        r["images"]["k"][0] = [1, 20]
        with self.assertRaises(ValueError):
            extend(base, r)
