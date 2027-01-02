import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_gap_extent as extent


class GapExtentTest(unittest.TestCase):
    def setUp(self):
        self.zone = np.zeros((51, 51), bool)
        self.zone[3:48, 3:48] = True
        self.ref = extent.Reference(self.zone, np.ones(3), 10)
        self.signals = np.zeros((3, 51, 51), "f")
        self.signals[:, 25, 20:31] = 2

    def test_edit_is_repeatable_and_confined_to_gap(self):
        image = np.full((51, 51, 3), 120, "B")
        for seed in range(6):

            def simulate(seed=seed):
                return extent.edit(image, self.zone, 10, np.random.default_rng(seed))

            out, mask = simulate()
            other, truth = simulate()
            self.assertTrue(mask.any())
            np.testing.assert_array_equal(out, other)
            np.testing.assert_array_equal(mask, truth)
            np.testing.assert_array_equal(out[~mask], image[~mask])
            self.assertFalse((mask & ~self.zone).any())
            self.assertTrue((out != image).any())
        self.assertTrue((image == 120).all())

    def test_features_use_only_pixels_close_to_warning_in_gap(self):
        selected, rows = extent.features(self.signals.max(0), self.zone, 10)
        self.assertFalse((selected & ~self.zone).any())
        self.assertFalse(selected[5, 25])
        self.assertTrue(selected[25, 25])
        self.assertEqual(rows.shape, (selected.sum(), 13))
        self.assertTrue(np.isfinite(rows).all())
        self.assertEqual((rows[:, 0] == 0).sum(), 11)

    def test_missing_examples_fall_back_to_existing_outlines(self):
        with patch.object(extent, "samples", return_value=[]):
            model = extent.Extent.learn(self.ref, [], [], 42)
            self.assertIsNone(model.cutoff)
            self.assertIsNone(extent.calibrate(None, self.ref, [], 42))
        with patch.object(extent, "fields", return_value=(self.signals, self.zone, 10)):
            masks = model.options(None)
            self.assertTrue(masks["adaptive"].any())
            np.testing.assert_array_equal(masks["joint"], masks["adaptive"])

    def test_calibration_counts_missed_pixels_outside_candidate_area(self):
        x = np.empty((2, 13))
        y = np.array([True, False])
        with (
            patch.object(extent, "samples", return_value=[(x, y, 3)]),
            patch.object(extent, "probs", return_value=np.array([0.56, 0.36])),
        ):
            self.assertAlmostEqual(extent.calibrate(None, self.ref, [], 7), 0.4)

    def test_only_agreement_allows_neural_outline(self):
        model = extent.Extent(self.ref, torch.nn.Identity(), 0.4)
        self.signals[2] = 0
        with (
            patch.object(extent, "fields", return_value=(self.signals, self.zone, 10)),
            patch.object(extent, "probs") as p,
        ):
            self.assertFalse(model.options(None)["joint"].any())
            p.assert_not_called()

    def test_empty_neural_prediction_preserves_previous_warning(self):
        model = extent.Extent(self.ref, torch.nn.Identity(), 0.4)
        with (
            patch.object(extent, "fields", return_value=(self.signals, self.zone, 10)),
            patch.object(
                extent, "probs", side_effect=lambda net, x: np.full(len(x), 0.45)
            ),
        ):
            a = model.options(None)
            np.testing.assert_array_equal(a["half"], a["adaptive"])
            self.assertGreater(a["joint"].sum(), a["adaptive"].sum())

    def test_prior_is_never_edited(self):
        model = Mock()
        outputs = extent.LearnedGaps([model]).options(None, self.zone)
        model.options.assert_not_called()
        for mask in outputs.values():
            np.testing.assert_array_equal(mask, self.zone)
