import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.live_composition_check import palette_rows
from normal_parts.surface_coherence import combine
from normal_parts.surface_palette import Palette, bins, density


class PaletteTests(unittest.TestCase):
    def setUp(self):
        self.area = np.ones((50, 50), bool)
        self.im = np.full((50, 50, 3), [40, 80, 170], dtype="B")
        self.pal = Palette.fit([self.im], [self.im], self.area)

    def test_bins_separate_intensity_from_spread(self):
        image = np.array([[0, 0, 255], [255, 255, 255], [255, 0, 0]], "B")
        np.testing.assert_equal(bins(image), [65535, 65280, 65535])
        self.assertEqual(density(np.eye(10, dtype=bool)), 10)

    def test_validation_controls_unknown_density(self):
        im = self.im.copy()
        im[20:32, 20:32] = 120
        pal = Palette.fit([self.im], [im], self.area)
        self.assertEqual(pal.limit, 144)
        self.assertIs(pal.refine(im, self.area), self.area)
        out = self.pal.candidate(im, self.area)
        self.assertTrue(out[25, 25])
        self.assertFalse(out[5, 5])

    def test_other_detector_has_priority(self):
        fn = Mock()
        check = combine(None, None, 42, fn)
        self.assertIs(check(self.im, self.area), self.area)
        fn.refine.assert_not_called()
        empty = np.zeros_like(self.area)
        self.assertIs(self.pal.refine(self.im, empty), empty)

    def test_replay_preserves_previous_and_checks_subset(self):
        rows = {"p": {"x": (8, [[0, 0], [6, 10]]), "y": (8, [[2, 4], [2, 4]])}}
        report = {
            "p": {"changes": {"42": {k: [[8, 6, 10], [8, 5, 6]] for k in rows["p"]}}}
        }
        palette_rows(rows, 42, report)
        self.assertEqual(rows["p"]["x"][1][-1], [5, 6])
        self.assertEqual(rows["p"]["y"][1][-1], [2, 4])
        rows["p"]["x"] = (8, [[0, 0], [6, 10]])
        report["p"]["changes"]["42"]["x"][1] = [8, 1, 9]
        with self.assertRaises(ValueError):
            palette_rows(rows, 42, report)

    def test_exact_outline_calibration_keeps_small_changes(self):
        im = self.im.copy()
        im[20:32, 20:32] = 120
        im[20:26, 20:32] = 60
        proposal = self.pal.candidate(im, self.area)
        self.pal.retained_limit = float(proposal.sum() / self.area.sum())
        self.assertIs(self.pal.refine(im, self.area), self.area)
        self.pal.retained_limit += 0.01
        np.testing.assert_equal(self.pal.refine(im, self.area), proposal)

    def test_no_room_for_calibration_disables_trimming(self):
        self.assertEqual(self.pal.retained_limit, 0)
        im = self.im.copy()
        im[20:32, 20:32] = 120
        self.assertIs(self.pal.refine(im, self.area), self.area)

    def test_repeated_fits_learn_same_guard_from_known_masks(self):
        area = np.ones((90, 90), bool)
        im = np.full((90, 90, 3), [40, 80, 170], dtype="B")
        first = Palette.fit([im] * 6, [im], area)
        second = Palette.fit([im] * 6, [im], area)
        self.assertGreater(first.retained_limit, 0)
        self.assertEqual(first.retained_limit, second.retained_limit)

    def test_constant_insert_does_not_justify_removing_textured_surroundings(self):
        im = self.im.copy()
        im[20:32, 20:32] = 120
        self.pal.retained_limit = 1.0
        self.assertIs(self.pal.refine(im, self.area), self.area)
