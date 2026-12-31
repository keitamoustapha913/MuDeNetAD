import unittest
from unittest.mock import Mock

import numpy as np
import torch

from material_absence import AbsenceLogit, MaterialAbsence, RemnantReview
from material_absence_check import screen
from material_absence_controls import controls


class AbsenceTests(unittest.TestCase):
    def setUp(self):
        self.images = np.full((24, 64, 96, 3), 80, np.uint8)
        self.images[:, 8:56, 12:44, 1] = 220
        self.empty = np.full_like(self.images[0], 80)
        self.prior = np.zeros((64, 96), bool)
        self.prior[14:28, 20:36] = True

    def test_learn_full_versus_partial(self):
        state = torch.get_rng_state()
        model = MaterialAbsence.fit(self.images, self.images[:8], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        actual = model.predict(self.empty, self.prior)
        self.assertEqual(int(actual.sum()), 48 * 32)
        partial = self.images[0].copy()
        partial[32:] = 80
        for image in (partial, self.images[0]):
            self.assertIs(model.predict(image, self.prior), self.prior)
        empty = np.zeros_like(self.prior)
        self.assertIs(model.predict(self.empty, empty), empty)
        outside = np.roll(self.prior, 50, 1)
        self.assertIs(model.predict(self.empty, outside), outside)

    def test_unreliable_region_disabled(self):
        model = MaterialAbsence.fit(self.images, [self.empty], 7)
        self.assertEqual(model.parts, [])

    def test_no_region(self):
        model = MaterialAbsence.fit([self.empty] * 8, [self.empty] * 8, 7)
        self.assertEqual(model.parts, [])

    def test_proposals_are_order_independent(self):
        model = MaterialAbsence([])
        a = np.zeros_like(self.prior)
        b = a.copy()
        a[10:30, 5:25] = True
        b[10:30, 30:50] = True
        for masks in ([a, b], [b, a]):
            model.proposals = Mock(return_value=masks)
            np.testing.assert_array_equal(
                model.predict(self.empty, self.prior), self.prior | a | b
            )

    def test_monotonicity(self):
        net = AbsenceLogit(12)
        x = torch.randn(32, 12)
        with torch.no_grad():
            net.weights.copy_(torch.linspace(-3, 3, 12))
            for stronger in x + torch.eye(12)[:, None, :]:
                self.assertTrue(torch.all(net(stronger) <= net(x)))

    def test_connected_remnant_controls(self):
        for seed in (42, 7):
            model = RemnantReview.fit(self.images, self.images[:8], seed)
            result = controls(model, self.images[:8])
            self.assertEqual(len(result), 1)
            alarms = result[0]["alarms"]
            self.assertEqual(alarms["0"], 8)
            self.assertEqual(alarms["0.125"], 0)
            self.assertEqual(alarms["1"], 0)

    def test_remnants_ignore_pixels_outside_footprint(self):
        model = RemnantReview.fit(self.images, self.images[:8], 42)
        image = self.empty.copy()
        image[:, 44:, 2] = 255
        np.testing.assert_array_equal(
            model.predict(self.empty, self.prior), model.predict(image, self.prior)
        )

    def test_screen_refuses_missing_photographs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            screen(Path(d), {"42": {"good/000": 0}})
