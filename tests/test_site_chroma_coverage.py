import unittest

import numpy as np

from normal_parts.site_chroma_coverage import coverage


class CoverageTests(unittest.TestCase):
    def test_overlapping_component_crops_count_each_pixel_once(self):
        mask = np.ones((8, 12), bool)
        core = np.array([[True, False, False], [False, False, False]])
        self.assertEqual(coverage(mask, core, [(3, 4), (5, 4)], 2), (16, 24))

    def test_coverage_counts_only_the_annotation(self):
        mask = np.eye(8, dtype=bool)
        core = np.eye(2, dtype=bool)
        self.assertEqual(coverage(mask, core, [], 2), (8, 0))
        self.assertEqual(coverage(mask, ~core, [(2, 2)], 2), (0, 4))
