import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_inventory_conflicts as review


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.model = review.accounting.Accounting(
            1, 5, [10, 20], None, None, 25, 8, None, 0.5, 50
        )
        self.image = np.zeros((60, 60, 3), "B")
        self.row = np.array([[0.9, 10, 10], [0.2, 15, 12]])
        self.pair = np.array([[[5, 30], [15, 30]], [[22, 40], [42, 40]]])

    def test_material_areas_exclude_partners_and_unchanged_warnings(self):
        counts = np.zeros((3, 5, 3), int)
        counts[:, :, 0] = [
            [100, 100, 10, 50, 50],
            [100, 100, 10, 10, 10],
            [10, 10, 10, 10, 10],
        ]
        np.testing.assert_array_equal(review.material_areas(counts), [0, 10, 0])

    def test_only_connected_foreground_expands(self):
        p = np.zeros((32, 32))
        p[4:9, 3:28] = 0.8
        p[20:25, 2:7] = 1
        d = np.full_like(p, 40)
        d[:, 11:17] = 0
        seed = np.zeros_like(p, bool)
        seed[5, 5] = True
        found = review.connected(p, d, seed, 6)
        self.assertTrue(found[10, 16])
        self.assertFalse(found[10, 42])
        self.assertFalse(found[42, 10])
        self.assertIsNone(review.connected(p, d, ~d.astype(bool), 6))

    def test_confirmed_pair_can_clear_tip_but_not_unrelated_mask(self):
        with (
            patch.object(review.accounting, "locate", return_value=self.pair),
            patch.object(review.accounting, "remainder", return_value=(25, None)),
        ):
            mask = review.predict(self.model, self.image, self.row, 80, True, False)
            self.assertIsNone(mask[0])
            self.assertFalse(mask[-1].any())
            self.assertEqual(
                review.predict(self.model, self.image, self.row, 80, False, False),
                (None,) * 3,
            )
            self.row[0, 1:] = self.pair[1, 0]
            self.assertEqual(
                review.predict(self.model, self.image, self.row, 80, True, False),
                (None,) * 3,
            )

    def test_rim_cannot_replace_global_or_smaller_warning(self):
        self.model.rim = (None,)
        rim = np.eye(60, dtype=bool)
        with (
            patch.object(review.accounting, "locate", return_value=self.pair),
            patch.object(review.accounting.sectors, "score", return_value=[None]),
            patch.object(
                review.accounting.sectors, "predict", return_value={"deformation": rim}
            ),
        ):
            for area in (40, 3600):
                self.assertEqual(
                    review.predict(
                        self.model, self.image, self.row, area, False, False
                    ),
                    (None,) * 3,
                )
            self.assertIs(
                review.predict(self.model, self.image, self.row, 100, False, False)[0],
                rim,
            )

    def test_tip_requires_original_pixels_not_just_equal_area(self):
        original = np.zeros((60, 60), bool)
        original[0:2, 0:2] = True
        tips = np.zeros((30, 30), "B")
        tips[1, 1] = 1
        context = ((None, None), None, None, None, [None])
        with (
            patch.object(review, "read", return_value=self.image),
            patch.object(review.identity, "width_from_masks", return_value=3),
            patch.object(review.identity, "endmask", return_value=tips),
            patch.object(review, "predict") as predict,
        ):
            list(
                review.inspect(
                    self.model, [None], [self.row], context, [4], [0], [original]
                )
            )
            self.assertFalse(predict.call_args.args[4])
