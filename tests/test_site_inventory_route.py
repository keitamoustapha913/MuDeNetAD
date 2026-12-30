import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_inventory_route as route


class RouteTests(unittest.TestCase):
    def test_inventory_selection_and_empty_prediction_policies(self):
        regional = np.zeros((3, 4, 5), bool)
        inventory = regional.copy()
        regional[:2, 1, 1] = True
        inventory[1:, 2, 3] = True
        common, chosen, a, b = route.routes(regional, inventory)
        np.testing.assert_array_equal(chosen, inventory)
        np.testing.assert_array_equal(common, regional)
        self.assertTrue(a[1, 1, 1] and not a[1, 2, 3])
        self.assertTrue(b[1, 2, 3] and not b[1, 1, 1])
        for option in (a, b):
            self.assertTrue(option[0, 1, 1] and option[2, 2, 3])
        for option in route.routes(regional, None):
            np.testing.assert_array_equal(option, regional)
        with self.assertRaises(ValueError):
            route.routes(regional, inventory[:2])

    def test_score_matches_grid_counts_in_noninteger_resize(self):
        rng = np.random.default_rng(42)
        raw = rng.random((5, 128, 128)) > 0.9
        target = rng.random((5, 231, 342)) > 0.7
        restored = route.restore(raw, target.shape[1:])
        grid = route.members.gr.compare_masks(raw[:, None], target, target.shape[1:])
        np.testing.assert_array_equal(route.score([restored], target), grid)

    def test_predict_without_annotations_and_keep_review_indices(self):
        masks = np.zeros((3, 4, 6), bool)
        masks[1] = True
        region = masks[1].copy()
        calls = []

        def record(i, prev, broad):
            calls.append((i, broad))
            return [prev]

        blanks = [(m, m, m) for m in masks]
        with (
            patch.object(route.inventory.lm, "alarms", return_value=blanks),
            patch.object(route.inventory, "load_mask", side_effect=AssertionError),
            patch.object(route.inventory, "borders", return_value=region),
        ):
            outputs = list(
                route.inventory.predictions(
                    masks, region, None, None, [[False]] * 3, masks, record
                )
            )
        self.assertEqual(calls, [(0, False), (1, True), (2, False)])
        np.testing.assert_array_equal(np.stack([o[-1] for o in outputs]), masks)


class OutlineTests(unittest.TestCase):
    def test_only_peaks_inside_the_mask_matter(self):
        mask = np.array(
            [[[True, True, False]], [[False, False, False]], [[True, True, True]]]
        )
        energy = np.array([[[2, 1, 100]], [[1, 2, 3]], [[0, 0, 0]]], dtype="f")
        expected = mask.copy()
        expected[0, 0, 1] = False
        np.testing.assert_array_equal(route.outlines.trim(mask, energy, 0.75), expected)

    def test_synthetic_thresholds_separate_two_error_levels(self):
        diff = np.array([[[1], [0.48], [0.2]]], dtype="f")
        target = np.array([[True, True, False]])
        for level in route.outlines.estimate_level(diff, target):
            self.assertTrue(0.2 <= level < 0.48)

    def test_all_policies_are_repeatable_and_never_expand_a_mask(self):
        rng = np.random.default_rng(42)
        mask = rng.random((3, 16, 24)) > 0.5
        mask[0] = False
        diff = rng.normal(size=(3, 1024, 6)).astype("f")
        with patch.object(
            route.outlines,
            "make_edits",
            return_value=(diff, rng.random((3, 32, 32)) > 0.9),
        ):

            def run():
                return route.outlines.compare(mask, diff, None, None, 42)

            result = run()
            np.testing.assert_array_equal(result, run())
        self.assertEqual(result.shape, (3, len(route.outlines.POLICIES), 16, 24))
        self.assertFalse((result & ~mask[:, None]).any())
        np.testing.assert_array_equal(result[:, 0], mask)
        np.testing.assert_array_equal(result[:, -1], result[:, 1] | result[:, 4])
        self.assertTrue(result[1:].any(axis=(2, 3)).all())
