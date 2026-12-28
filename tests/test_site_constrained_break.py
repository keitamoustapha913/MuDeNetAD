import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_break import BreakCheck, site_support


class SiteCompletionTest(unittest.TestCase):
    def setUp(self):
        self.cell = np.zeros((24, 32), bool)
        self.cell[2:18, :15] = True
        self.template = np.ones((6, 12), bool)
        self.fragment = SimpleNamespace(scale=1, template=self.template)
        self.mass = SimpleNamespace(labels=np.where(self.cell, 1, 2))
        self.check = BreakCheck(self.template, np.eye(2)[None], 0.64)
        self.visible = np.zeros_like(self.cell)
        self.visible[4:10, 1:7] = True
        self.prior = np.zeros_like(self.cell)
        self.prior[5:10, 7:12] = True

    def test_only_extend_in_direction_of_component_without_edge_wrap(self):
        mask = site_support(self.cell, np.array([1.0, 0.0]), self.template)
        self.assertTrue(mask[4, 17])
        self.assertFalse(mask[4, 18] or mask[4, -1] or mask[18, 4])
        np.testing.assert_array_equal(
            mask, site_support(self.cell, np.array([-1.0, 0.0]), self.template)
        )

    def review(self, coverage, candidate):
        with (
            patch(
                "normal_parts.site_break.weakest", return_value=(coverage, self.visible)
            ),
            patch("normal_parts.site_break.complete", return_value=candidate),
        ):
            return self.check.review(self.fragment, self.mass, None, self.prior)

    def test_weak_evidence_requires_support_for_missing_material(self):
        candidate = self.prior.copy()
        candidate[10, 7] = True
        self.assertIs(self.review(0.72, candidate), candidate)
        self.assertIs(self.review(0.82, candidate), self.prior)
        self.prior[4:6, 2:7] = True
        self.assertIs(self.review(0.72, self.prior & self.visible), self.prior)

    def test_protect_disjoint_and_visible_material_warnings(self):
        self.assertIs(self.review(0.3, self.visible), self.prior)
        self.prior = self.visible.copy()
        self.assertIs(self.review(0.3, self.cell), self.prior)

    def test_skip_empty_and_large_warnings(self):
        with patch("normal_parts.site_break.weakest") as weakest:
            for prior in (np.zeros_like(self.cell), self.cell):
                self.assertIs(
                    self.check.review(self.fragment, self.mass, None, prior), prior
                )
            weakest.assert_not_called()
