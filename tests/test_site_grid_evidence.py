import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_grid_evidence as ge


class GridEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.zeros((100, 120), "f")
        self.depth[10:90, 10:110] = 30
        self.score = np.where(self.depth > 0, -4.0, 4.0)
        self.score[40:56, 50:64] = 6.0
        self.im = np.zeros((*self.depth.shape, 3), "B")
        self.base = self.depth > 0
        self.area = SimpleNamespace(
            inv=SimpleNamespace(region=~self.base), hist=None, threshold=2.0
        )
        self.outside = SimpleNamespace(radius=5, model=None)
        self.model = ge.GridEvidence(self.area, self.outside, 25)

    def test_strong_exposed_region_inside_enclosure(self):
        weights, labels = ge.openings(self.score, self.depth, 5)
        self.assertEqual(weights.max(), 224)
        np.testing.assert_array_equal(weights[labels] > 25, self.score == 6)
        self.assertFalse(ge.openings(abs(self.score), self.depth, 5)[0].any())

    def test_preserve_replacements_and_inventory(self):
        for before, mask in [(~self.base, self.base), (self.base, ~self.base)]:
            out = self.model.options(self.im, self.base, self.base, mask, before)
            for m in out:
                self.assertIs(m, self.base)
        self.assertIsNone(ge.GridEvidence.learn(None, self.outside, [self.im]))

    def test_material_and_exterior_keep_independent_evidence(self):
        prior = self.base.copy()
        prior[1, 1] = True
        rare = np.zeros_like(self.depth)
        rare[20, 20] = 3
        with (
            patch.object(ge.exterior, "signal", return_value=(self.score, self.depth)),
            patch.object(ge, "surprise", return_value=rare),
        ):
            material, local, complete = self.model.options(
                self.im, prior, self.base, self.base, prior
            )
        self.assertTrue(material[1, 1] and material[20, 20])
        self.assertEqual(material.sum(), 2)
        self.assertEqual(local.sum(), 226)
        np.testing.assert_array_equal(local, complete)

    def test_validation_controls_new_alarms(self):
        empty = np.zeros_like(self.base)
        with patch.object(ge.exterior, "signal", return_value=(self.score, self.depth)):
            learned = ge.GridEvidence.learn(self.area, self.outside, [self.im])
            self.assertEqual(learned.limit, 224)
            self.assertFalse(
                learned.options(self.im, empty, empty, empty, empty)[-1].any()
            )
            self.assertEqual(
                self.model.options(self.im, empty, empty, empty, empty)[-1].sum(), 224
            )
