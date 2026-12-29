import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_direction_review as dr


class DirectionReviewTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((49, 106))
        self.axes = np.stack([np.dstack((x, y)), np.dstack((x, y + 60))])
        span = SimpleNamespace(
            limits=(np.array([50, 80]), 6, 1), weak=2, partner=None, dense=(None,) * 4
        )
        self.twin = SimpleNamespace(
            span=span,
            head=(0, 8, 12, 25),
            bounds=(0, 18, 0, 12),
            templates=None,
            net=None,
        )
        self.image = np.zeros((120, 120, 3), "B")

    def test_short_pair_needs_both_possible_extensions(self):
        with patch.object(dr, "predict", return_value=np.array([79.0, 82.0])):
            continuous, discrete = dr.repairs(
                self.twin, self.image.shape[:2], self.axes, np.array([50, 50]), range(2)
            )
        self.assertTrue(discrete[24, 75] and discrete[84, 75])
        self.assertFalse(discrete[24, 35] or discrete[84, 85])
        self.assertTrue(continuous[84, 81] and not discrete[84, 81])

    def test_bad_partner_estimate_keeps_incoming_warning(self):
        with patch.object(dr, "predict", return_value=np.array([103.0, 50.0])):
            self.assertIsNone(
                dr.repairs(
                    self.twin, self.image.shape[:2], self.axes, np.array([30, 80]), [0]
                )
            )

    def test_partial_view_requires_reversal(self):
        scores = np.array([4, 3, 0])
        with (
            patch.object(
                dr.extent_dense,
                "observe",
                return_value=(scores, np.array([80, 80]), self.axes),
            ),
            patch.object(dr, "predict", return_value=np.array([50.0, 80.0])),
        ):
            for reverse in [False, True]:
                corrected = self.axes.copy()
                if reverse:
                    corrected[0, :, :, 0] = 105 - corrected[0, :, :, 0]
                with patch.object(
                    dr.site_shortfall,
                    "align",
                    return_value=(corrected, np.array([30, 80])),
                ):
                    result = dr.review(self.twin, self.image)
                    self.assertEqual("direction_review" in result, reverse)
                    if reverse:
                        self.assertTrue(result["direction_review"][24, 65])

    def test_no_inventory_needs_no_files(self):
        rows = [(True, False, 0, 0, 0)]
        result = dr.extend(None, {42: {"material_presence": rows}}, {})
        for key in dr.METHODS:
            self.assertEqual(result[42][key], rows)
