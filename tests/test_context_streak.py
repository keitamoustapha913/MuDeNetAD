import unittest

import numpy as np
import torch

from context_streak import features, observe, outline, synthetic
from context_streak_report import results


class StreakTests(unittest.TestCase):
    def test_constant(self):
        lines, tiles = observe(np.zeros((256, 256, 3), np.uint8))
        self.assertEqual(lines.shape, (0, 2, 2))
        self.assertEqual(tiles.shape, (0, 17, 32))

    def test_orientation(self):
        line = np.array([[30.0, 50.0], [120.0, 50.0]])
        band = np.zeros(17, bool)
        band[3:7] = True
        a = outline((256, 256), line, band)
        b = outline((256, 256), line[::-1], band[::-1])
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a[46, 60])
        self.assertFalse(a[56, 60])

    def test_synthetic(self):
        x = torch.zeros(64, 17, 32)
        y, target = synthetic(x)
        self.assertEqual(features(y).shape, (64, 51))
        self.assertFalse(y[target == 0].any())
        self.assertTrue(((target.sum(1) >= 2) & (target.sum(1) <= 8)).all())

    def test_replay(self):
        output = list(results())
        self.assertEqual(len({r[0] for r in output if len(r) <= 3}), 5)
        self.assertEqual(sum(len(r) > 3 for r in output), 32)

    def test_before_alignment(self):
        from context_streak_live import render

        image = np.zeros((256, 256, 3), np.uint8)
        altered, target = render(image, np.random.default_rng(116))
        lines, tiles, coverage = observe(altered, target)
        self.assertEqual(len(lines), len(tiles))
        self.assertEqual(coverage.shape, (len(lines), 17))
        self.assertGreater(coverage.max(), 0.8)
        self.assertFalse(image.any())
        self.assertLessEqual(coverage.max(), 1.0)

    def test_whole_photo_replay(self):
        rows = list(results(True))
        self.assertEqual(len({r[0] for r in rows if len(r) <= 3}), 5)
        self.assertEqual(sum(len(r) > 3 for r in rows), 64)

    def test_spatial_features(self):
        from context_streak_live import describe

        im = np.zeros((100, 200, 3), np.uint8)
        line = np.array([[[0.0, 20.0], [100.0, 20.0]]], dtype="f")
        tiles = np.zeros((1, 17, 32), "f")
        v = describe(im, line, tiles, True)
        np.testing.assert_allclose(v[0, -5:].numpy(), [0.25, 0.2, 1.0, 1.0, 0.0])
        torch.testing.assert_close(v, describe(im, line[:, ::-1], tiles, True))

    def test_spatial_replay(self):
        from context_streak_report import spatial

        self.assertEqual(len(list(spatial())), 64)

    def test_confirm_photo(self):
        from unittest.mock import Mock

        from context_streak_live import Verified

        empty = np.zeros((4, 4), bool)
        mask = np.eye(4, dtype=bool)
        model = Verified(Mock(), Mock())
        model.rendered.refine.return_value = mask
        model.reference.options.return_value = []
        self.assertIs(model.refine(None, empty), empty)
        model.reference.options.return_value = [("distance0", ~mask)]
        self.assertIs(model.refine(None, empty), mask)
        self.assertIs(model.refine(None, mask), mask)

    def test_confirmed_coverage(self):
        from context_streak_report import verified

        rows = [r for r in verified() if len(r) > 3]
        self.assertEqual(len(rows), 8)
        for *_, scores, found in rows:
            self.assertEqual(found, ["structural_anomalies/062"])
            self.assertEqual(scores[2], 0)
