import unittest

import numpy as np

from normal_parts.mobile_ridge import measure, outline
from normal_parts.mobile_ridge_results import extend


class MobileRidge(unittest.TestCase):
    def test_texture_penalty(self):
        view = np.zeros((51, 64), "f")
        view[20:30] = 180
        smooth = measure((100, None, view))[0]
        view[20:30, ::2] = 220
        self.assertLess(measure((100, None, view))[0], smooth / 10)
        view[:] = 180
        self.assertEqual(measure((100, None, view))[0], 0)

    def test_trace_both_ends(self):
        im = np.zeros((80, 200), "B")
        im[37:44, 20:180] = 180
        view = im[15:66, 60:124].astype("f")
        base, grown = outline(im, (100, (50, 40, 150, 40), view))
        self.assertTrue(np.all(grown[base]))
        self.assertTrue(grown[40, 25] and grown[40, 175])
        self.assertFalse(grown[40, 5] or grown[20, 70])

    def test_preserve_and_validate(self):
        rec = {"limit": 4, "images": {"a": [5, 50, [[20, 25], [30, 40]]]}}
        self.assertEqual(extend({"a": (50, [[0, 0]])}, rec)["a"][1][-1], [30, 40])
        self.assertEqual(extend({"a": (50, [[3, 5]])}, rec)["a"][1][-1], [3, 5])
        rec["images"]["a"][2][-1] = [30, 32]
        with self.assertRaises(ValueError):
            extend({"a": (50, [[0, 0]])}, rec)
