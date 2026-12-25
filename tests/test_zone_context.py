"""Normal-only shape corruption and full-region learning."""

import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.zone_context import ZoneContext, augment, fit


class ZoneContextTest(unittest.TestCase):
    def setUp(self):
        image = np.zeros((112, 112, 3), "uint8")
        cv.rectangle(image, (22, 44), (54, 68), (90, 175, 205), -1)
        cv.line(image, (54, 56), (96, 56), (170, 170, 170), 2)
        mask = image.any(axis=2)
        self.row = (
            image,
            np.zeros_like(image),
            mask,
            np.column_stack(np.where(mask))[:, ::-1].mean(0),
        )

    def test_bend_includes_both_paths(self):
        source, _, mask, _ = self.row
        for mode in [6, 7]:
            im, target = augment(self.row, mode, np.random.default_rng(42))
            self.assertTrue(((target > 0) & mask & ~im.any(2)).any())
            self.assertTrue(((target > 0) & ~mask & im.any(2)).any())
            np.testing.assert_array_equal(im[:, :35], source[:, :35])

    def test_training_edits_preserve_sources(self):
        before = self.row[0].copy()
        for mode in range(13):
            result, target = augment(self.row, mode, np.random.default_rng(2))
            self.assertEqual(target.any(), mode != 0)
            self.assertEqual(result.shape, before.shape)
            self.assertTrue(np.all((target >= 0) & (target <= 1)))
            if 1 <= mode <= 5:
                self.assertFalse(result[target > 0].any())
        np.testing.assert_array_equal(self.row[0], before)

    def test_network_uses_zone_projection(self):
        tiles = self.row[0][None, None]
        model = fit([self.row], tiles, 42, steps=2)
        self.assertFalse(model.training)
        self.assertTrue(torch.isfinite(model(torch.from_numpy(tiles[0]))).all())
        detector = ZoneContext()
        detector.model = model
        detector.regions = [(0, 0, 112)]
        score, index, logits = detector.response(self.row[0])
        self.assertEqual(logits.shape, (56, 56))
        self.assertEqual(index, 0)
        detector.limit = score
        self.assertIsNone(detector.predict(self.row[0]))


class RefinementTest(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock

        self.detector = ZoneContext()
        self.detector.compact = 0.7
        self.support = Mock()
        self.support.typical = np.array([800.0])
        self.full = np.ones((112, 112), bool)
        self.support.observe.return_value = (self.full, None)
        self.empty = np.zeros_like(self.full)
        self.mask = self.empty.copy()
        self.mask[25:45, 35:75] = True
        self.detector.predict = Mock(return_value=self.mask)

    def test_count_alarm_survives_thin_attachment(self):
        self.mask[34, 75:110] = True
        self.assertIsNone(self.detector.refine(None, self.full, self.support))

    def test_compact_insertion_must_overlap_count_alarm(self):
        other = self.empty.copy()
        other[:10] = True
        self.assertIsNone(self.detector.refine(None, other, self.support))
        predicted = self.detector.refine(None, self.full, self.support)
        self.assertTrue(predicted[self.mask].all())
        self.assertFalse(predicted[:10].any())

    def test_local_mark_requires_small_foreground_region(self):
        self.assertIsNone(self.detector.refine(None, self.empty, self.support))
        self.mask[:, 45:] = False
        np.testing.assert_array_equal(
            self.detector.refine(None, self.empty, self.support), self.mask
        )
        self.support.observe.return_value = (self.empty, None)
        self.assertIsNone(self.detector.refine(None, self.empty, self.support))
