import unittest
from unittest.mock import Mock

import numpy as np

from context_rescue import Rescue
from context_rescue_report import combined, decide, results


class RescueTests(unittest.TestCase):
    def test_only_empty(self):
        local, edges = Mock(), Mock()
        review = Rescue(local, edges)
        old = np.eye(4, dtype=bool)
        self.assertIs(review.refine(None, old), old)
        local.predict.assert_not_called()
        edges.options.assert_not_called()

    def test_same_location(self):
        local, edges = Mock(), Mock()
        review = Rescue(local, edges)
        mask = np.eye(4, dtype=bool)
        empty = np.zeros_like(mask)
        local.predict.return_value = mask
        edges.options.return_value = [("net0", ~mask), ("distance0", mask)]
        self.assertIs(review.refine(None, empty), empty)
        edges.options.return_value = [("net1", mask)]
        self.assertIs(review.refine(None, empty), mask)

    def test_bad_intersection(self):
        with self.assertRaises(ValueError):
            decide([5, 2, 2], {"net0": [[5, 3, 3], [5, 3, 3]]}, "overlap")

    def test_all_products(self):
        rows = {(m, i): stats for m, i, *stats in results()}
        for i in (0, 1):
            self.assertEqual(rows["local", i][:2], [418, 28])
            self.assertEqual(rows["overlap", i][:2], [418, 0])
            self.assertEqual(
                rows["overlap", i][-1],
                [("splicing_connectors", "structural_anomalies/044", [438, 249, 301])],
            )
        totals = combined()
        self.assertEqual(totals["passed"], 15)
        self.assertEqual(totals["all"]["structural_anomalies"]["overlap"], 418)
