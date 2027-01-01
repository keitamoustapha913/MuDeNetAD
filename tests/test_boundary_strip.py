import unittest

import numpy as np
import torch

from boundary_strip import features, proposals
from boundary_strip_report import NAMES, prior, read, report, tables


class Constant:
    def __init__(self, value):
        self.value = value

    def __call__(self, z):
        return torch.full((len(z), 1), self.value, dtype=torch.float32)


class StripTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((32, 32, 3), np.uint8)
        self.image[:, 16:] = 180
        self.mask = self.image[:, :, 0] > 0

    def test_inward_direction(self):
        y, x = np.array([16]), np.array([15])
        a = features(self.image, self.mask, y, x)
        b = features(self.image[::-1, ::-1], self.mask[::-1, ::-1], 31 - y, 31 - x)
        np.testing.assert_allclose(a, b)
        self.assertEqual(a.shape, (1, 119))
        self.assertLess(a[0, 0], a[0, 16])

    def test_controls(self):
        nets = [Constant(10), Constant(-10)]
        edits = proposals(nets, self.image, self.mask)
        self.assertEqual(list(edits), NAMES)
        np.testing.assert_array_equal(edits["agree_0.95_both"], self.mask)
        self.assertGreater(edits["paint_0.99_add"].sum(), self.mask.sum())
        self.assertLess(edits["mixed_0.99_both"].sum(), self.mask.sum())
        self.assertEqual(proposals(nets, self.image, np.zeros_like(self.mask)), {})

    def test_no_erasure(self):
        small = np.zeros_like(self.mask)
        small[16, 16] = True
        for edited in proposals([Constant(-10)] * 2, self.image, small).values():
            np.testing.assert_array_equal(edited, small)

    def test_archives(self):
        original = prior()
        self.assertEqual(sum(map(len, original.values())), 1568)
        for seed in (42, 7):
            archive = read(seed, original)
            for i in range(len(NAMES)):
                stats = report(tables(original, archive, i))
                self.assertEqual(stats["all"]["combined"]["healthy_alarms"], 0)

    def test_limit(self):
        from boundary_strip import bounded, expand

        self.assertTrue(bounded(100, 110))
        self.assertFalse(bounded(100, 111))
        self.assertIs(expand(Constant(10), self.image, self.mask), self.mask)
        large = np.ones((96, 96), bool)
        large[:5] = False
        im = np.zeros((96, 96, 3), np.uint8)
        out = expand(Constant(10), im, large)
        np.testing.assert_array_equal(
            out, proposals([Constant(10)] * 2, im, large)["paint_0.95_add"]
        )
        self.assertGreater(out.sum(), large.sum())

    def test_growth_control(self):
        from boundary_strip_report import changes, guarded

        original = prior()
        baseline = report(original)["all"]["structural_anomalies"]
        for seed in (42, 7, 13, 29):
            archive = read(seed, original)
            changed = guarded(original, archive)
            stats = report(changed)
            self.assertEqual(stats["passed"], 15)
            self.assertGreater(changes(original, changed, True)[-1], 0)
            for metric in ("pooled", "mean"):
                self.assertGreater(
                    stats["all"]["structural_anomalies"][metric], baseline[metric]
                )
            self.assertLess(changes(original, tables(original, archive, 0))[-1], 0)
