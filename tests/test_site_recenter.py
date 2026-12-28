import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_recenter as rc


class RecenterTest(unittest.TestCase):
    def setUp(self):
        self.pop = SimpleNamespace(count=1, radius=10)
        self.p = np.array([[1.0, 40.0, 40.0]])
        self.rows = np.zeros((1, 80, 128), "f")
        self.empty = np.zeros((81, 81), bool)
        self.disk = rc.disk(self.empty.shape, (40, 40), 20)
        model = SimpleNamespace(pop=self.pop, bounds=[(13, 23), (16, 24)])
        self.det = rc.Recenter(model, 100, self.disk.sum(), 13, None, 0.95, 10)

    def test_refine_uses_best_view(self):
        with (
            patch.object(rc, "radialmap", return_value=np.arange(121)[:, None, None]),
            patch.object(rc, "distances", return_value=abs(np.arange(121) - 73)),
        ):
            self.det.model.bank = None
            views = rc.refine(None, self.p, self.det.model)
        self.assertEqual(views.item(), 73)

    def test_persistent_bright_center(self):
        self.rows[:, :10] = 150
        with (
            patch.object(rc, "refine", return_value=self.rows),
            patch.object(rc, "familiar", return_value=False),
        ):
            raw, checked = self.det.contents(None, self.empty, self.p, self.rows)
        np.testing.assert_array_equal(raw, rc.disk(self.empty.shape, (40, 40), 13))
        np.testing.assert_array_equal(checked, raw)

    def test_identity_change_preserves_warning(self):
        with (
            patch.object(rc, "refine", return_value=self.rows),
            patch.object(rc, "familiar", side_effect=[True, True, False]),
        ):
            raw, checked = self.det.contents(None, self.disk, self.p, self.rows)
        self.assertFalse(raw.any())
        self.assertIs(checked, self.disk)

    def test_reject_shifted_reflection(self):
        self.rows[:, :10] = 150
        with (
            patch.object(rc, "refine", return_value=np.zeros_like(self.rows)),
            patch.object(rc, "familiar", return_value=True),
        ):
            raw, checked = self.det.contents(None, self.disk, self.p, self.rows)
        self.assertTrue(raw.any())
        self.assertFalse(checked.any())

    def test_peak_can_cross_angle_zero(self):
        scores = np.zeros((1, 128), "f")
        scores[0, [-1, 0, 1]] = 0.99
        with (
            patch.object(rc, "sample", return_value=(self.p, self.rows)),
            patch.object(rc, "predict", return_value=scores),
        ):
            _, _, total, peak = self.det.options(None, self.empty)
        self.assertFalse(total.any())
        self.assertTrue(peak[40, 60])
        self.assertFalse(peak[40, 40])

    def test_broad_weak_response_needs_existing_warning(self):
        scores = np.full((1, 128), 0.6, "f")
        with (
            patch.object(rc, "sample", return_value=(self.p, self.rows)),
            patch.object(rc, "predict", return_value=scores),
            patch.object(rc, "refine", return_value=self.rows),
            patch.object(rc, "familiar", return_value=False),
        ):
            _, _, total, peak = self.det.options(None, self.empty)
            refined = self.det.options(None, self.disk)[-1]
        self.assertTrue(total.any())
        self.assertFalse(peak.any())
        self.assertTrue(refined.any())
        self.assertFalse(refined[40, 40])

    def test_skip_large_and_ineligible(self):
        prior = ~self.empty
        self.assertTrue(all(x is prior for x in self.det.options(None, prior)))
        self.assertIsNone(rc.Recenter.learn(None, [], [], 42))
