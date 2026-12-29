import unittest

import numpy as np

from normal_parts import site_boundary_support as support


class BoundarySupportTest(unittest.TestCase):
    def test_multiple_openings_and_unsupported_edge(self):
        depth = np.indices((30, 100))[0]
        scores = np.zeros_like(depth)
        scores[8, 10] = scores[4, 90] = 3
        mask = np.ones_like(depth, bool)
        mask[0, 10] = False
        result = support.supported(mask, depth, scores, 4)
        self.assertTrue(result[1, 10] and result[1, 90])
        self.assertFalse(result[0, 10] or result[0, 50])
        self.assertTrue(result[8:].all())
        self.assertFalse(support.supported(mask, depth, scores, 8)[1, 90])

    def test_no_model_preserves_predictions(self):
        from pathlib import Path

        rows = [(False, True, 25, 30, 20)]
        result = support.extend(Path("."), {7: {"anchors": rows}}, {})
        for key in support.METHODS:
            self.assertEqual(result[7][key], rows)
