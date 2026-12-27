import unittest

import numpy as np

from normal_parts.block_blend import adjust
from normal_parts.block_blend_results import review
from normal_parts.block_extent_results import replay, report
from normal_parts.extent_mass_results import read


class BlendTest(unittest.TestCase):
    def test_normal_reference(self):
        grids = np.ones((5, 2, 2))
        grids[:3, 0, 1] = 0
        result = adjust(grids, 3)
        self.assertGreater(result[3, 0, 1], result[3, 0, 0])
        grids[-1] = 0
        np.testing.assert_array_equal(result[3], adjust(grids, 3)[3])

    def test_repeat(self):
        d = read("block_blend")
        old = read("block_extent")
        prior = read("block_joint")
        for s in ("42", "7"):
            self.assertEqual(
                review(d, prior, "region", s)[:2],
                report(replay(old, prior, "region", s)),
            )
            for method in ("region", "mild"):
                original = review(d, prior, method, s, refresh=True)
                adjusted = review(d, prior, "lowadj" + method, s, refresh=True)
                self.assertEqual(original[1]["combined"][3], adjusted[1]["combined"][3])
