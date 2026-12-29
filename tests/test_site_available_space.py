import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_available_space as space


class AvailableSpaceTests(unittest.TestCase):
    def setUp(self):
        self.field = np.ones((32, 32), bool)
        self.model = SimpleNamespace(
            boundary=self.field,
            population=SimpleNamespace(count=2),
            pattern=np.zeros((11, 11)),
        )
        self.span = SimpleNamespace(
            limits=(np.array([40, 60]), 5, 1), weak=0.5, partner=None, dense=[None]
        )
        self.mask = np.zeros_like(self.field)
        self.mask[10:15, 10:15] = True
        self.record = (np.array([2, -1]), np.array([40, 60]), None)

    def test_registered_points_follow_motion(self):
        frames = [
            (np.zeros(2), np.eye(2), np.array([100, 80])),
            (np.array([100, 20]), np.array([[0, 1], [-1, 0]]), np.array([100, 80])),
        ]
        local = np.array([[10, 10], [70, 70]])
        rows = [
            np.column_stack([np.ones(2), origin + local @ axes])
            for origin, axes, _ in frames
        ]
        result = space.margins(frames, rows, self.model)
        np.testing.assert_allclose(result, [[0, 0], [25, 0]])

    def test_width_uses_only_nearby_confident_pixels(self):
        scores = np.zeros_like(self.field, dtype="f")
        scores[10, 16] = 1
        scores[10, 28] = 1
        scores[10, 15] = 0.9
        self.assertEqual(space.clearance(self.mask, scores, 5), 2)
        self.assertEqual(space.clearance(self.mask, scores, 1), 0)

    def test_free_space_respects_boundary_and_occupied_area(self):
        field = self.field.copy()
        field[:, 0:5] = False
        mask = space.free(field, self.mask, 4)
        self.assertFalse(mask[15, 6])
        self.assertFalse(mask[14, 18])
        self.assertTrue(mask[14, 19])
        np.testing.assert_array_equal(
            space.free(field, self.mask, 0), field & ~self.mask
        )

    def review(self, area, values, record=None):
        with patch.object(space.geometry, "occupied", return_value=self.mask):
            return space.proposals(
                self.model,
                self.span,
                self.field,
                (False, True, area, 0, 0),
                None,
                record or self.record,
                values,
                [10, 20],
                2,
            )

    def test_independent_contrast_confirms_missing_part(self):
        self.assertEqual(set(self.review(1, [9, 20])), {"neural_count"})
        self.assertEqual(self.review(1, [10, 19]), {})
        self.assertIn("calibrated", self.review(1, [9, 19]))

    def test_strong_detection_preserves_local_warning(self):
        record = (np.array([3, 2]), np.array([40, 60]), None)
        self.assertEqual(self.review(12, [5, 6], record), {})

    def test_short_pair_uses_nonempty_partner_prediction(self):
        record = (np.array([3, 2]), np.array([30, 42]), None)
        with patch.object(space, "repair", return_value=self.mask):
            result = self.review(self.field.size, [21, 31], record)
        np.testing.assert_array_equal(result["calibrated"], self.mask)
        np.testing.assert_array_equal(result["confirmed"], ~self.mask)

    def test_unqualified_products_keep_original_counts(self):
        rows = [(True, False, 0, 0, 0)]
        self.assertEqual(
            space.extend({42: {"duplicate": rows}}, {}),
            {42: dict.fromkeys(space.METHODS, rows)},
        )
