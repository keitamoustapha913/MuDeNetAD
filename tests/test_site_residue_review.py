import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_residue_review as review


class ResidueReviewTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((20, 30), bool)
        self.mask[6:15, 11:20] = True
        self.template = np.ones((5, 9), bool)

    def options(self, area=10, limit=80, radius=4, joint=None):
        return review.proposals(
            (40, 60), area, (81, self.mask), (0, joint), limit, radius, self.template
        )

    def test_require_failed_assignment_and_strict_area_evidence(self):
        self.assertFalse(self.options(joint=np.zeros_like(self.mask)))
        self.assertFalse(self.options(area=0))
        self.assertFalse(self.options(area=162))
        self.assertFalse(self.options(limit=81))

    def test_place_learned_outline_at_widest_point(self):
        result = self.options()
        expected = np.zeros((40, 60), bool)
        expected[18:23, 26:35] = True
        np.testing.assert_array_equal(result["template"], expected)
        self.assertEqual(result["unassigned"].sum(), 324)
        self.assertFalse(result["thick_region"][12, 22])

    def test_narrow_remainder_uses_texture_mask(self):
        result = self.options(radius=5)
        np.testing.assert_array_equal(result["template"], result["unassigned"])

    def test_footprint_fills_holes(self):
        pattern = np.zeros((11, 11), "B")
        pattern[2:9, 2:9] = 200
        pattern[4:7, 4:7] = 0
        self.assertEqual(review.footprint(pattern).sum(), 49)

    def test_no_inventory_keeps_prior(self):
        rows = [(True, False, 3, 0, 0)]
        result = review.extend(None, {7: {"coincident": rows}}, {}, {})
        self.assertEqual(result[7], dict.fromkeys(review.METHODS, rows))

    def test_capture_is_calibrated_only_on_validation(self):
        model = SimpleNamespace(boundary=np.ones((40, 60), bool))
        captures = {}
        with (
            patch.object(review.residue, "learn", return_value="net"),
            patch.object(
                review.residue,
                "measure",
                side_effect=[
                    ((3, None), (0, None), None),
                    ((9, None), (0, None), None),
                ],
            ) as measure,
        ):
            review.residue.evaluate(
                model,
                None,
                ([], ["v", "w"], ["t"]),
                ([], ["a", "b"], ["c"]),
                [(True, False, 1, 0, 0)],
                [None],
                7,
                capture=captures,
            )
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(captures[7][2:], (9, ["c"]))
