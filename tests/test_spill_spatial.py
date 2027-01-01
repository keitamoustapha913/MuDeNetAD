import unittest

import numpy as np

from patch_context import PatchContext, reduce_image
from spill_spatial import evidence, field, prefer


class SpatialTests(unittest.TestCase):
    def test_dense_scores(self):
        images = np.random.default_rng(42).integers(0, 256, (8, 48, 64, 3), dtype="B")
        small = np.stack([reduce_image(im) for im in images])
        net = PatchContext(small, 42, steps=2)
        dense = field(net, images[0])
        for pos in [(0, 0), (6, 3), (11, 15)]:
            self.assertAlmostEqual(dense[pos], net.score(small[0], pos), places=5)

    def test_aligned_comparison(self):
        bank = np.zeros((20, 2, 2), "f")
        bank[:, 1, 1] = np.arange(20)
        region = np.zeros((8, 8), bool)
        self.assertIsNone(evidence(bank, bank[-1], region))
        region[-1, -1] = True
        self.assertEqual(evidence(bank, bank[-1], region)[3:], [19, 20])

    def test_decisions(self):
        high = [1, 0, 1, 20, 20]
        low = [0, 0, 1, 8, 20]
        panel = [[low, high, high], [low, low, high]]
        self.assertTrue(prefer(5, 3, 2, panel))
        self.assertFalse(prefer(3, 5, 2, panel))
        self.assertTrue(prefer(3, 5, 2, panel, "either"))
        self.assertFalse(prefer(0, 5, 0, panel))
        with self.assertRaises(ValueError):
            prefer(3, 5, 4, panel)

    def test_sweep(self):
        from spill_spatial_report import audit

        rows = list(audit())
        self.assertEqual(len(rows), 32)
        for group, minimum, context, changes, product, all_products, passed in rows:
            if 0.6 <= minimum <= 0.8:
                self.assertEqual(passed, 15)
                self.assertGreater(all_products[1], 89.73)
                if context:
                    self.assertEqual(
                        changes,
                        ["structural_anomalies/" + k for k in ("010", "016", "024")],
                    )
                    self.assertAlmostEqual(product[0], 92.80847)
                else:
                    self.assertLess(product[0], 88)
