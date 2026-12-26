import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.distinct_parts import DistinctParts, overlap
from normal_parts.inventory_source_results import audit


class DistinctTest(unittest.TestCase):
    def test_partial_and_complete_duplicates(self):
        m = np.zeros((3, 8, 16), bool)
        m[0, :4, :4] = True
        m[1, :4, 4:8] = True
        self.assertEqual(overlap(m), 0)
        m[2, :4, 2:6] = True
        self.assertEqual(overlap(m), 0.5)
        m[2, :, :] = True
        self.assertEqual(overlap(m[::-1]), 1)

    @patch("normal_parts.distinct_parts.occupancy", side_effect=[0.1, 0.2, 0.2, 0.8])
    def test_strictly_more_than_validation(self, measure):
        inv = Mock()
        inv.detector.locate.return_value = ([1, 2], [3, 4])
        inv.surplus.inspect.side_effect = lambda *args: (
            {"combined": 1, "verified": 2},
            3,
        )
        guard = DistinctParts(inv, [1, 2])
        self.assertIs(guard.masks, inv.surplus.masks)
        self.assertIn("combined", guard.inspect(None, None)[0])
        self.assertEqual(guard.inspect(None, None), ({"verified": 2}, 3))

    def test_inventory_mismatch(self):
        with self.assertRaises(ValueError):
            audit({"42": {"images": {}}}, {"42": {"k": [["DualInventory", [1, 0, 2]]]}})
