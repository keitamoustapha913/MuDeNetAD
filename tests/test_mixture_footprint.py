import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import mixture_footprint as mf
from normal_parts.live_composition_check import footprint_rows


class MixtureFootprintTests(unittest.TestCase):
    def setUp(self):
        self.part = np.zeros((10, 20), bool)
        self.part[:, :10] = True
        self.field = Mock()
        self.refine = mf.MixtureFootprints(
            [mf.Footprint(self.part, self.field, 0.75)]
        ).predict

    def test_only_exact_full_region_enters_refinement(self):
        for prior in (np.zeros_like(self.part), ~self.part, np.roll(self.part, 1, 1)):
            self.assertIs(self.refine(None, prior), prior)
        self.field.assert_not_called()

    def test_visible_material_is_clipped_to_region(self):
        scores = np.ones(self.part.shape)
        scores[:2] = 0.5
        self.field.return_value = scores
        result = self.refine(None, self.part.copy())
        self.assertEqual(result.sum(), 80)
        self.assertFalse((result & ~self.part).any())
        self.assertEqual(self.part.sum(), 100)

    def test_missing_material_keeps_expected_location(self):
        self.field.return_value = np.zeros(self.part.shape)
        np.testing.assert_array_equal(self.refine(None, self.part.copy()), self.part)

    def test_coverage_fence(self):
        self.assertAlmostEqual(mf.coverage_floor([0, 0.8, 0.85, 0.9, 1]), 0.65)
        self.assertEqual(mf.coverage_floor([0, 0.2, 0.3, 0.4, 0.7]), 0.5)

    def test_isolated_material_is_excluded(self):
        labels = np.zeros((10, 20), int)
        labels[:, :5] = 1
        labels[:, 5:10] = 2
        labels[:, 15:] = 3
        images = np.zeros((5, 10, 20, 3), "B")
        with (
            patch.object(mf.material_regions, "discover", return_value=labels),
            patch.object(
                mf.material_extent,
                "train",
                return_value=lambda im: np.ones(self.part.shape),
            ) as learn,
        ):
            model = mf.MixtureFootprints.fit(images, images, 42)
        self.assertEqual(len(model.models), 2)
        self.assertEqual(learn.call_count, 3)
        np.testing.assert_array_equal(learn.call_args.args[1], self.part)
        for part in model.models:
            self.assertFalse((part.part & (labels == 3)).any())

    def test_replay_preserves_an_earlier_change(self):
        rows = {"example": {"a": (100, [[70, 102]]), "b": (100, [[90, 110]])}}
        report = {
            "example": {key: [[100, 90, 110], [100, 85, 90]] for key in ("a", "b")}
        }
        result = footprint_rows(rows, report)
        self.assertEqual(result["example"]["a"][-1][-1], [70, 102])
        self.assertEqual(result["example"]["b"][-1][-1], [85, 90])

    def test_shared_field_distinguishes_empty_from_occupied(self):
        self.field.return_value = np.zeros(self.part.shape)
        shared = Mock()
        model = mf.Footprint(self.part, self.field, 0.75, (shared, 0.9))
        occupied = np.ones(self.part.shape)
        occupied[0] = 0
        shared.return_value = occupied
        mask = model.refine(None)
        self.assertEqual(mask.sum(), 90)
        self.assertFalse((mask & ~self.part).any())
        occupied[1] = 0
        np.testing.assert_array_equal(model.refine(None), self.part)

    def test_specific_material_takes_priority(self):
        self.field.return_value = np.ones(self.part.shape)
        shared = Mock()
        model = mf.Footprint(self.part, self.field, 0.75, (shared, 0.9))
        np.testing.assert_array_equal(model.refine(None), self.part)
        shared.assert_not_called()

    def test_confidence_uses_half_of_healthy_log_odds(self):
        self.assertAlmostEqual(mf.interior_cutoff([0.85, 0.95]), 0.75)
        for scores in ([], [0.2], [0.5], [1.0]):
            self.assertEqual(mf.interior_cutoff(scores), 0.5)

    def test_low_confidence_edges_count_for_presence_only(self):
        scores = np.full(self.part.shape, 0.65)
        scores[3:9] = 0.95
        self.field.return_value = scores
        shared = Mock()
        model = mf.Footprint(self.part, self.field, 0.75, (shared, 0.9), cutoff=0.8)
        np.testing.assert_array_equal(model.refine(None), self.part & (scores > 0.8))
        shared.assert_not_called()

    def test_no_confident_interior_preserves_visible_warning(self):
        scores = np.full(self.part.shape, 0.65)
        scores[:2] = 0.1
        self.field.return_value = scores
        model = mf.Footprint(self.part, self.field, 0.75, cutoff=0.8)
        np.testing.assert_array_equal(model.refine(None), self.part & (scores > 0.5))
