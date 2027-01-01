import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_cap import CapReview, outline, select, spread


class CapTests(unittest.TestCase):
    def test_require_neutral_agreement(self):
        for key in ("both2", "neutralnet2", "neutralnear2"):
            self.assertIsNone(select(0, {key: (1.2, 100)}))
        self.assertIsNone(select(201, {"neutralboth2": (1.2, 100)}))

    def test_color_and_padding(self):
        a = np.full((41, 36, 3), 100, "B")
        self.assertEqual(spread(a), 0)
        a[:, :, 0] += 20
        self.assertEqual(spread(a), 20)
        y, x = np.mgrid[:49, :38]
        grid = np.stack([x, y], 2)
        small = outline(y.shape, grid, 0)
        large = outline(y.shape, grid, 2)
        self.assertGreater(large.sum(), small.sum())
        self.assertFalse((small & ~large).any())

    def test_live_selection(self):
        prior = SimpleNamespace(predict=lambda im: np.zeros_like(im))
        model = SimpleNamespace(options=lambda im: [("neutralboth2", (1.2, im))])
        mask = np.eye(2, dtype=bool)
        self.assertIs(CapReview(prior, model).predict(mask), mask)

    def test_replay(self):
        from normal_parts.shared_cap_report import apply, data

        for seed in (42, 7):
            b, p, r = data(seed)
            revised = apply(b, p, r, select)
            changes = [(k, v) for k, v in revised[p].items() if v != b[p][k]]
            self.assertEqual(
                changes,
                [
                    ("structural_anomalies/026", [1416, 1294, 1526]),
                    ("structural_anomalies/035", [1545, 1418, 1534]),
                ],
            )
