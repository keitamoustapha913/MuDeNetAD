import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_surface_origin import Inspector, Origin, clusters, train


class OriginTests(unittest.TestCase):
    def setUp(self):
        self.zone = np.zeros((12, 12), bool)
        self.zone[:, :6] = True
        self.blank = np.zeros_like(self.zone)
        self.scores = np.zeros_like(self.zone, dtype="f")
        self.scores[1:4, 1:4] = 0.9
        self.scores[7, 1] = 0.9
        self.part = Mock(zone=self.zone, region=self.zone, count=3)
        self.check = Origin(self.part, lambda im: (self.scores, 0), 2, 30)

    def test_isolated_warnings_scored_separately(self):
        self.scores[9, 1] = 0.5
        self.assertEqual(len(list(clusters(self.scores))), 2)
        out = self.check.options(None, self.blank)
        self.assertEqual(out["joint"].sum(), 9)
        self.assertFalse(self.blank.any())

    def test_broad_warning_can_be_replaced(self):
        out = self.check.options(None, self.zone)
        self.assertEqual(out["joint"].sum(), 9)
        self.assertTrue(np.array_equal(out["add"], self.zone))
        self.assertIs(out["prior"], self.zone)

    def test_keep_local_and_unrelated_alarms(self):
        prior = self.blank.copy()
        prior[9, 1] = True
        self.assertEqual(self.check.options(None, prior)["joint"].sum(), 10)
        prior[:, 10] = True
        self.assertIs(self.check.options(None, prior)["joint"], prior)

    @patch("normal_parts.shared_surface_origin.field")
    @patch("normal_parts.shared_surface_origin.peaks")
    def test_excess_requires_merged_centers(self, peaks, field):
        self.check.predict = lambda im: (self.scores, 31)
        peaks.return_value = [1, 2, 3]
        out = self.check.options(None, self.blank)
        self.assertTrue(np.array_equal(out["area"], self.zone))
        self.assertEqual(out["joint"].sum(), 9)
        peaks.return_value = [1, 2]
        self.assertTrue(
            np.array_equal(self.check.options(None, self.blank)["joint"], self.zone)
        )
        self.check.predict = lambda im: (self.scores, 30)
        self.assertEqual(self.check.options(None, self.blank)["joint"].sum(), 9)

    def test_ineligible_products_pass_through(self):
        base = Mock()
        base.predict.return_value = self.zone
        self.assertIs(Inspector(base, []).predict(None), self.zone)

    @patch("normal_parts.shared_surface_origin.field")
    def test_training_is_repeatable_and_handles_empty_class(self, field):
        field.return_value = self.blank
        im = np.random.default_rng(42).integers(0, 256, (48, 48, 3), dtype="B")
        self.assertIsNone(train([im], self.zone, ~self.zone, 7))
        field.return_value = self.zone.copy()
        field.return_value[:6] = False
        state = torch.get_rng_state()
        a, b = [train([im], self.zone, ~self.zone, 7)(im) for _ in range(2)]
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(a[0][:, 12:].any())
