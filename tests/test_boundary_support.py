import unittest
from unittest.mock import patch

import numpy as np

from boundary_affinity import band
from boundary_support import review, stratify, supported


class SupportTest(unittest.TestCase):
    def test_components_and_whole_mask_are_different(self):
        mask = np.zeros((100, 100), bool)
        mask[10:60, 10:60] = True
        mask[70:80, 70:80] = True
        mask[90, 10:90] = True
        edge = band(mask)
        core, majority = supported(mask, edge)
        self.assertTrue(majority[15, 15])
        self.assertTrue(core[71, 71])
        self.assertFalse(majority[71, 71])
        self.assertFalse(core[90, 30])
        with patch("boundary_support.proposals", return_value={"trim95": mask & ~edge}):
            out = review(None, None, mask)
        self.assertTrue(out["majority"][70, 70])
        self.assertFalse(out["core"][70, 70])
        self.assertTrue(out["core"][90, 30])
        self.assertFalse(out["whole"][90, 30])
        self.assertFalse(out["whole"][10, 10])
        self.assertTrue(all(not (m & ~mask).any() for m in out.values()))

    def test_sizes_include_unchanged_nonempty_photos(self):
        lines = [f"p structural_anomalies/{i} 10 0 0 1 {i}" for i in range(1, 7)]
        rows = {"structural_anomalies/4": {"trim95": [10, 1, 2]}}
        groups = stratify(["p", 42, rows], lines)
        self.assertEqual(groups[0], [2, 1, 2, 0, 0, 0])
        self.assertEqual(groups[1][:5], [2, 3, 4, 0, 1])
        self.assertEqual(groups[2], [2, 5, 6, 0, 0, 0])
