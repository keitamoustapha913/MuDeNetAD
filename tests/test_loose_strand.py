import unittest

import numpy as np

from normal_parts.loose_strand import parts
from normal_parts.loose_strand_results import compare


class TestLooseStrand(unittest.TestCase):
    def test_require_complete_primary_path_and_detached_fragment(self):
        mask = np.zeros((40, 100), bool)
        self.assertIsNone(parts(mask))
        mask[10:15, :] = True
        mask[20:25, 10:30] = True
        mask[30:35, :20] = True
        width, labels, fragments = parts(mask)
        self.assertEqual(width, 5)
        self.assertEqual(fragments, [(labels[20, 10], 100, 5)])
        mask[:, :20] = False
        self.assertEqual(parts(mask)[2], [])

    def test_reject_inconsistent_overlap(self):
        record = {
            "pixels": 100,
            "limits": {"min": 4, "max": 6, "area": 2},
            "images": {"a": [10, {"area": [3, 9], "matched": [4, 8]}]},
        }
        with self.assertRaises(ValueError):
            compare({"a": [10, 0, 0]}, record)
