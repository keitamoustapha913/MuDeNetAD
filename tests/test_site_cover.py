import unittest

import numpy as np

from normal_parts.site_cover import METHODS, Cover, outline
from normal_parts.site_cover_results import apply


class CoverTests(unittest.TestCase):
    def test_skip(self):
        model = Cover((), {}, {}, {})
        for active in (True, False):
            mask = np.array([[active]])
            self.assertIs(model.predict(None, mask, material_route=active), mask)

    def test_separate(self):
        a = np.zeros((32, 32), "f")
        a[2, 2] = 5
        a[24, 24] = 4
        m = outline(a, (24, 24), (128, 128))
        self.assertTrue(m[96, 96])
        self.assertFalse(m[8, 8])

    def test_shared_peak(self):
        opts = {q: [2, 3, 5] for q in ("joint", "detail", "relative")}
        r = [dict.fromkeys(set(METHODS) - {"joint"}, 1), {"a": [4, opts]}]
        self.assertEqual(apply({"a": [4, 0, 0]}, r)["a"], [4, 3, 5])
        self.assertEqual(apply({"a": [4, 1, 1]}, r)["a"], [4, 1, 1])
        opts["joint"][0] = 3
        with self.assertRaises(ValueError):
            apply({"a": [4, 0, 0]}, r)
