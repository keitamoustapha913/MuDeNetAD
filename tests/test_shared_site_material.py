import unittest

import numpy as np
import torch

from normal_parts.shared_site_material import (
    maps,
    outline,
    peak,
    reference,
    repaint,
    scores,
    train,
)


class MaterialTest(unittest.TestCase):
    def setUp(self):
        self.im = np.full((48, 64, 3), 25, "B")
        self.im[10:30, 12:38] = (20, 120, 240)

    def test_paint_preserves_background_and_varies_foreground(self):
        changed, mask = repaint(self.im, 50, np.random.default_rng(42))
        np.testing.assert_array_equal(changed[:6], self.im[:6])
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[0, 0])
        self.assertFalse(np.array_equal(changed[20, 20], self.im[20, 20]))

    def test_keep_only_regions_with_strong_evidence(self):
        x = np.zeros((48, 64), "f")
        x[5:16, 5:16] = 1
        x[30:44, 40:51] = 0.6
        mask = outline(x, 0.8)
        self.assertTrue(mask[10, 10])
        self.assertFalse(mask[36, 46])
        self.assertFalse(outline(x, peak(x)).any())

    def test_palette_and_background_gaps(self):
        ref = reference([self.im] * 2)
        raw = maps(self.im, ref)
        self.assertEqual(raw.shape, (48, 64, 24))
        self.assertFalse(raw[:, :, 3:6].any())
        self.assertFalse(raw[:, :, 9].any())
        change = self.im.copy()
        change[1, 2] = (255, 0, 0)
        self.assertGreater(maps(change, ref)[1, 2, 9], 0)

    def test_repeat(self):
        ref = reference([self.im] * 2)
        a, b = [train([self.im] * 2, ref, 50, 42) for _ in range(2)]
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y)
        result = scores(self.im, ref, a)
        self.assertTrue(np.isfinite(result["learned"]).all())
        self.assertEqual(result["palette"].shape, self.im.shape[:2])
