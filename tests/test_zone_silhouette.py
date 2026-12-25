"""Structural completion within normal repeated regions."""

import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from normal_parts.shared_inventory import SharedInventory
from normal_parts.zone_silhouette import (
    ZoneSilhouette,
    consensus,
    deform,
    gap_energy,
    silhouette,
    train_thin,
)


class SilhouetteTests(unittest.TestCase):
    def setUp(self):
        im = np.zeros((112, 112, 3), "uint8")
        cv.rectangle(im, (20, 42), (54, 70), (155, 173, 201), -1)
        cv.line(im, (54, 56), (96, 56), (72, 80, 113), 2)
        source = silhouette(im, np.zeros_like(im))
        mask = source[:, :, 0] > 0
        self.row = source, mask, np.column_stack(np.where(mask))[:, ::-1].mean(0)

    def test_contrast_preserves_faint_material(self):
        im, _, _ = self.row
        np.testing.assert_array_equal(im[56, 80], [255, 255, 0])
        np.testing.assert_array_equal(im[56, 40], [255, 255, 255])
        self.assertFalse(silhouette(im, im).any())

    def test_cut_and_bend_supply_spatial_targets(self):
        im, mask, _ = self.row
        for mode in range(1, 10):
            altered, target = deform(self.row, mode, np.random.default_rng(42))
            self.assertTrue(((target > 0) & mask).any())
            self.assertTrue((altered != im).any())
            if mode in [6, 7, 8]:
                self.assertTrue(((target > 0) & ~mask & altered.any(2)).any())
            else:
                self.assertFalse(altered[target > 0].any())

    def test_reflections_realign_without_crossing_regions(self):
        a = self.row[0]
        masks = np.stack([a, np.roll(a, 11, 0)])

        def first(x):
            return x[:, :, :, 0].float()

        np.testing.assert_array_equal(consensus(first, masks), masks[:, :, :, 0])

    def test_energy_excludes_visible_material(self):
        values = np.zeros((112, 112), "f")
        values[56, 24] = 11
        values[18, 12] = 3
        values[20, 82] = -6
        self.assertEqual(gap_energy(values, self.row[0]), 3.0)

    def test_score_limit_and_projection(self):
        model = ZoneSilhouette()
        model.regions = [(10, 12, 16)]
        model.limit = 3.0
        model.response = Mock(return_value=(3.0, 0, np.ones((8, 8), "f") * 2))
        im = self.row[0]
        self.assertIsNone(model.predict(im))
        model.limit = 2.9
        expected = np.zeros((112, 112), bool)
        expected[12:28, 10:26] = True
        np.testing.assert_array_equal(model.predict(im), expected)
        model.response = Mock(return_value=(5.0, 0, np.ones((8, 8), "f")))
        self.assertIsNone(model.predict(im))

    def test_short_fit(self):
        masks = self.row[0][None, None]
        model = train_thin([self.row], masks, 42, steps=2)
        self.assertFalse(model.training)
        output = consensus(model, masks[0])
        self.assertEqual(output.shape, (1, 56, 56))
        self.assertTrue(np.isfinite(output).all())

    def test_existing_decisions_and_vacancies_are_protected(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        im, mask, _ = self.row
        model.zone_silhouette = Mock()
        model.support.predict.return_value = (mask, 1, 0)
        self.assertEqual(model.predict(im)[1], ["missing"])
        model.zone_surface = Mock()
        model.zone_surface.predict.return_value = mask
        model.support.predict.return_value = (mask, 0, 0)
        self.assertEqual(model.predict(im)[1], ["zone_damage"])
        model.zone_silhouette.predict.assert_not_called()
        model.zone_completion = Mock()
        model.zone_completion.predict.return_value = mask
        model.zone_silhouette.predict.return_value = None
        self.assertEqual(model.predict(im)[1], ["zone_completion"])
        model.zone_silhouette.predict.return_value = ~mask
        scores, events = model.predict(im)
        self.assertEqual(events, ["zone_silhouette"])
        np.testing.assert_array_equal(scores > 0, ~mask)
