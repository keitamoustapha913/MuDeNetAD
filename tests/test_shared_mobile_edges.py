import unittest

import numpy as np

from normal_parts.shared_mobile_edges import MobileEdgeReview, select
from normal_parts.shared_mobile_insert import Inventory


class MobileEdgeTests(unittest.TestCase):
    def test_terminal_preserves_local_damage(self):
        opts = {"end": (2, 700)}
        self.assertIsNone(select(900, opts))
        self.assertEqual(select(0, opts), "end")
        self.assertEqual(select(3500, opts), "end")
        self.assertIsNone(select(0, opts, terminals=False))

    def test_contour_priority(self):
        opts = {"end": (1, 700), "circle": (30, 2000), "contour": (30, 2400)}
        self.assertEqual(select(0, opts), "contour")
        self.assertEqual(select(0, opts, "circle"), "circle")

    def test_shape_assignment(self):
        class Space:
            def extract(self, im):
                return None, [
                    (3000, 70, 42, np.array([50, 28]), np.array([1.0, 0.0]), []),
                    (400, 50, 8, np.array([50, 72]), np.array([1.0, 0.0]), []),
                ]

        inv = Inventory()
        inv.space = Space()
        inv.shape = np.array([[400, 50, 8]])
        mask = inv.long_mask(np.zeros((100, 100, 3), "B"))
        self.assertTrue(mask[72, 50])
        self.assertFalse(mask[28, 50])

    def test_passthrough(self):
        class Prior:
            def predict(self, x):
                return x

        mask = np.zeros((24, 32), bool)
        self.assertIs(MobileEdgeReview(Prior(), None).predict(mask), mask)

    def test_replay(self):
        from normal_parts.shared_mobile_insert_report import report, selected

        for seed, hits in [(42, 59), (7, 58)]:
            stats = report(selected(seed))
            self.assertEqual(stats["passed"], 12)
            row = stats["products"]["screw_bag"]
            self.assertEqual(row["structural_anomalies"]["overlap"], hits)
            self.assertGreater(row["logical_anomalies"]["pooled"], 80)
