import unittest

from normal_parts.site_stain import accept
from normal_parts.site_stain_results import apply


class StainTests(unittest.TestCase):
    def test_require_spatial_overlap(self):
        self.assertFalse(accept(80, 100, 30, 30, 0))
        self.assertTrue(accept(80, 100, 30, 30, 26))

    def test_preserve_compact_and_large_warnings(self):
        for size in (0, 32, 151):
            self.assertFalse(accept(size, 100, 30, 30, 30))

    def test_overlap_with_truth_does_not_select(self):
        rows = {"n": {"p": [40, 20, 80]}}
        self.assertEqual(
            apply(rows, {"n": [100, {"p": [0, 30, 30, 30]}]})["n"]["p"], [40, 0, 30]
        )
        self.assertEqual(apply(rows, {"n": [100, {"p": [30, 30, 30, 0]}]}), rows)
