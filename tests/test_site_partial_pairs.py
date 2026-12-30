import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_partial_pairs as pairs


class PartialPairTests(unittest.TestCase):
    def test_require_distinct_levels_for_both_sizes(self):
        sizes = [40, 70]
        rows = np.array(
            [[size, 10, 100, size, 0, level] for size in sizes for level in (70, 90)],
            float,
        )
        self.assertIsNone(pairs.contours.locate(rows, sizes))
        found = pairs.contours.locate(rows, sizes, min_levels=2)
        np.testing.assert_allclose(found[:, 1, 0] - found[:, 0, 0], sizes)
        rows[-1, -1] = 70
        self.assertIsNone(pairs.contours.locate(rows, sizes, min_levels=2))

    def test_reject_equal_healthy_maximum(self):
        with patch.object(pairs, "measure", return_value=(5, None, None)):
            self.assertEqual(pairs.predict(None, None, None, 5), (None, None))

    def test_boundary_preserves_flat_mask_and_retracts_blurred_support(self):
        image = np.zeros((90, 110, 3), "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[15:75, 15:95] = True
        np.testing.assert_array_equal(pairs.boundary(image, mask, 24), mask)
        image[20:70, 20:90] = 180
        result = pairs.boundary(image, mask, 24)
        self.assertTrue(result[40, 50])
        self.assertFalse(result[15, 50])
        self.assertFalse((result & ~mask).any())

    def test_require_both_midpoints_in_inventory_region(self):
        from types import SimpleNamespace

        model = SimpleNamespace(
            count=1,
            cutoff=0.5,
            roi=np.zeros((30, 30), bool),
            sizes=(10, 20),
            unit=5,
            net=None,
        )
        model.roi[5, 5] = True
        row = np.array([[0.9, 10, 10]])
        pair = np.array([[[5, 10], [15, 10]], [[30, 40], [50, 40]]])
        with (
            patch.object(pairs.extent_sets, "proposals", return_value=[]),
            patch.object(pairs.contours, "locate", return_value=pair),
            patch.object(
                pairs.accounting, "remainder", return_value=(10, None)
            ) as score,
        ):
            self.assertIsNone(pairs.measure(None, row, model))
            score.assert_not_called()
            model.roi[20, 20] = True
            self.assertEqual(pairs.measure(None, row, model)[0], 10)
