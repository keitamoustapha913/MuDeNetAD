import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_radial_cut as radial
from normal_parts.site_cut_extent import CutExtent
from normal_parts.site_exposure import Support


class CutExtentTests(unittest.TestCase):
    def test_paired_training_changes_only_shadow_strength(self):
        image = np.full((72, 360, 3), 200, "B")
        a, b = np.random.default_rng(42), np.random.default_rng(42)
        changed = False
        for _ in range(12):
            dark, mask = radial.simulate(image, a, full=True)
            faint, target = radial.simulate(image, b, full=True, fade=4)
            np.testing.assert_array_equal(mask, target)
            self.assertTrue((faint >= dark).all())
            self.assertTrue((faint[mask == 0] == 200).all())
            changed |= bool((faint > dark).any())
        self.assertTrue(changed)
        self.assertEqual(a.random(), b.random())

    def test_connected_outline_only_extends_current_region_across_seam(self):
        raw = np.zeros((36, 180), "f")
        raw[6:20, 0] = 1
        raw[6:20, 179] = 0.25
        raw[6:20, 30] = 0.8
        score = np.zeros_like(raw)
        score[10, 0] = 1
        default = radial.connected(raw, score)
        low = radial.connected(raw, score, 0.1)
        self.assertEqual(default.sum(), 14)
        self.assertEqual(low.sum(), 28)
        self.assertFalse(low[:, 30].any())
        self.assertTrue(low[default].all())

    def test_refiner_cannot_trigger_its_own_alarm(self):
        prior = np.zeros((240, 240), bool)
        im = np.zeros((*prior.shape, 3), "B")
        base = radial.RadialCut(Support(prior, 64, 100), None, np.ones(9))
        model = CutExtent(base, None)
        with (
            patch("normal_parts.site_cut_extent.centers", return_value=[(120, 120)]),
            patch.object(
                radial, "fields", return_value=np.ones((1, 36, 180), "f")
            ) as fields,
        ):
            self.assertFalse(model.predict(im, prior).any())
            fields.assert_called_once()
            prior[0, 0] = True
            self.assertIs(model.predict(im, prior), prior)
            fields.assert_called_once()

    def test_choice_learns_when_expansion_improves_dice(self):
        from normal_parts.site_cut_choice import Choice

        x = np.tile([[-1, 0], [1, 0]], (20, 1))
        dice = np.tile([[90, 60, 65], [60, 75, 90]], (20, 1))
        choice = Choice.fit(x, dice)
        self.assertEqual(choice.choose(x[0]), 0)
        self.assertEqual(choice.choose(x[1]), 2)
        same = Choice.fit(x, np.full_like(dice, 75))
        self.assertEqual(same.choose(x[0]), 0)

    def test_no_detected_validation_edits_keep_original(self):
        from normal_parts.site_cut_choice import Choice

        with patch(
            "normal_parts.site_cut_choice.examples",
            return_value=[(True, False, None, None), (False, True, None, None)],
        ):
            self.assertIsNone(Choice.learn(None, []))

    def test_candidate_features_stay_finite_without_expansion(self):
        from normal_parts.site_cut_choice import candidates, describe

        raw = np.zeros((36, 180), "f")
        raw[6:20, 0] = 1
        score = radial.responses(raw)[4]
        masks = candidates(raw, raw, score)
        for mask in masks:
            np.testing.assert_array_equal(mask, raw > 0)
        features = describe(raw, raw, masks)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features.shape, (15,))

    def test_inventory_preserves_default_and_selects_requested_model(self):
        from normal_parts.site_inventory import Inventory

        for mode, expected in [(True, radial.RadialCut), ("selected", CutExtent)]:
            with (
                patch.object(Inventory, "_discover", return_value=Inventory(object())),
                patch.object(expected, "learn") as fit,
            ):
                inventory = Inventory.learn([], [], 7, radial_cut=mode)
                self.assertIs(inventory.radial_cut, fit.return_value)
                fit.assert_called_once_with([], [], 7)
        with (
            patch.object(Inventory, "_discover", return_value=Inventory(object())),
            self.assertRaisesRegex(ValueError, "Unknown radial cut mode"),
        ):
            Inventory.learn([], [], 7, radial_cut="unknown")
