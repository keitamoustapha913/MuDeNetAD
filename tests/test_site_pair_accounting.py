import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_pair_accounting as accounting


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.model = accounting.Accounting(1, 5, [10, 20], None, None, 25, 8, None)
        self.image = np.zeros((60, 60, 3), "B")
        self.points = np.array([[0.9, 10, 10], [0.2, 15, 12]])
        self.pair = np.array([[[5, 30], [15, 30]], [[22, 40], [42, 40]]])

    def test_coverage_includes_parts_and_leaves_space_between(self):
        mask = accounting.coverage((60, 60), self.pair, self.points[:1, 1:], 5)
        self.assertEqual(mask[10, 10], 1)
        self.assertEqual(mask[30, 12], 1)
        self.assertEqual(mask[40, 35], 1)
        self.assertEqual(mask[20, 10], 0)

    def test_different_warning_keeps_priority(self):
        with patch.object(accounting, "locate", side_effect=AssertionError):
            for area in (0, 20):
                self.assertEqual(
                    self.model.predict(self.image, self.points, area, 30),
                    (None, None, None),
                )

    def test_pair_alone_cannot_cancel_extra_material(self):
        with (
            patch.object(accounting, "locate", return_value=self.pair),
            patch.object(accounting, "remainder", return_value=26),
        ):
            plain, checked, final = self.model.predict(self.image, self.points, 30, 30)
        self.assertFalse(plain.any())
        self.assertIsNone(checked)
        self.assertIsNone(final)

    def test_rim_can_replace_cleared_length_warning(self):
        self.model.rim = (None,)
        damage = np.eye(60, dtype=bool)
        with (
            patch.object(accounting, "locate", return_value=self.pair),
            patch.object(accounting, "remainder", return_value=25),
            patch.object(accounting.sectors, "score", return_value=[None]),
            patch.object(
                accounting.sectors, "predict", return_value={"deformation": damage}
            ),
        ):
            _, checked, final = self.model.predict(self.image, self.points, 30, 30)
        self.assertFalse(checked.any())
        self.assertIs(final, damage)

    def test_missing_pair_preserves_prediction(self):
        with patch.object(accounting, "locate", return_value=None):
            self.assertEqual(
                self.model.predict(self.image, self.points, 30, 30), (None, None, None)
            )
