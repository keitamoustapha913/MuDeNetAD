import unittest

import numpy as np

from normal_parts.mobile_reflect import color, differences, refine
from normal_parts.mobile_reflect_results import extend


class Reflect(unittest.TestCase):
    def test_require_two_differences(self):
        im = np.zeros((80, 80, 3), "B")
        im[20:40, 20:40] = [10, 35, 60]
        self.assertIsNone(color(im, np.ones(6)))
        im[20:40, 20:40] = [10, 120, 180]
        self.assertEqual(differences(im)[1].min(), -170)
        score, core, wide = color(im, np.ones(6))
        self.assertEqual(score, 400)
        self.assertEqual(core.sum(), 400)
        self.assertTrue(wide[core].all())

    def test_keep_empty_and_unstable_regions(self):
        base = {"a": (100, [[0, 0]]), "b": (100, [[10, 30]])}
        images = {k: ["color", 2.0, 100, [[25, 30], [50, 70]]] for k in base}
        record = {"images": images, "limits": [2] * 6}
        self.assertEqual(extend(base, record)["b"][1][-1], [10, 30])
        for item in images.values():
            item[3][0] = [45, 60]
        rows = extend(base, record)
        self.assertEqual(rows["a"][1][-1], [0, 0])
        self.assertEqual(rows["b"][1][-1], [50, 70])

    def test_cross_section_follows_dark_edges(self):
        im = np.full((100, 200), 70, "B")
        im[42:56, 20:180] = 180
        im[45:48, 20:180] = 230
        view = im[25:76, 50:114].astype("f")
        body, full = refine(im, (100, (50, 50, 150, 50), view))
        self.assertTrue(body[54, 100])
        self.assertFalse(body[57, 100])
        self.assertTrue(full[body].all())
