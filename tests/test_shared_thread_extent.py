import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_thread_extent as te


class ThreadExtentTests(unittest.TestCase):
    def setUp(self):
        self.crop = np.zeros((33, 184), "B")
        self.pose = SimpleNamespace(
            crop=self.crop, origin=np.array([16.0, 16.0]), axis=np.array([1.0, 0.0])
        )
        self.prior = np.zeros_like(self.crop)
        self.prior[2:10, 50:60] = 1
        self.scores = np.zeros((24, 184), "f")
        self.scores[:8, 52:64] = 2
        self.scores[:8, 90:100] = 3

    def test_deformations_reproducible_and_clipped_to_shaft(self):
        for distorted in [True, False]:
            a, b = [
                te.simulated(
                    self.pose, 100, np.random.default_rng(42), distorted=distorted
                )
                for _ in range(2)
            ]
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)
                self.assertEqual(x.shape, self.crop.shape)
            self.assertTrue(a[1].any())
            self.assertFalse(a[1][:, :32].any() or a[1][:, 116:].any())
        self.assertFalse(self.crop.any())

    def test_keep_only_touching_outline_on_either_side(self):
        for flip in (False, True):
            prior = self.prior[::-1] if flip else self.prior
            result = te.refine((flip, self.scores), prior, 1)
            expected = np.zeros_like(prior)
            expected[:8, 52:64] = 1
            np.testing.assert_array_equal(result, expected[::-1] if flip else expected)
            np.testing.assert_array_equal(
                te.refine((flip, self.scores), prior, 2), prior
            )

    def test_empty_alarm_never_starts_refinement(self):
        context = Mock()
        context.select.return_value = {"joint": np.zeros_like(self.prior)}
        net = Mock()
        model = te.Extent(context, net, 1)
        self.assertFalse(model.select(self.crop)["joint"].any())
        net.assert_not_called()

    def test_calibration_compares_retaining_previous_and_refining(self):
        context = Mock()
        context.select.return_value = {"joint": self.prior}
        logits = self.scores.copy()
        logits[5:10, 54:61] = 1
        correct = te.connected(logits, self.prior, 1)
        net = Mock(return_value=torch.tensor(logits[None]))
        with (
            patch.object(te.thread, "repeating", return_value=True),
            patch.object(te, "simulated") as sim,
        ):
            sim.return_value = (self.crop, correct)
            self.assertEqual(te.calibrate(context, net, [(self.pose, 100)], 7), 1)
            sim.return_value = (self.crop, self.prior)
            self.assertIsNone(te.calibrate(context, net, [(self.pose, 100)], 7))
        self.assertIsNone(te.calibrate(context, net, [], 7))

    def test_live_and_comparison_modes_match(self):
        context = Mock()
        context.select.return_value = {"joint": self.prior}
        net = Mock(return_value=torch.tensor(self.scores[None]))
        model = te.Extent(context, net, 1)
        row = [(self.pose, 100)]
        empty = self.crop > 0
        out = model.decide(row, empty)
        live = model.decide(row, empty, compare=False)
        np.testing.assert_array_equal(live["joint"], out["joint"])
        np.testing.assert_array_equal(out["union"], out["previous"] | out["joint"])
        self.assertTrue(out["joint"].any())
        self.assertFalse(empty.any())

    def test_preserve_upstream_warning_and_missing_context(self):
        model = te.Extent(Mock(), Mock(), None)
        self.assertIs(model.decide([], self.prior)["joint"], self.prior)
        model.context.verified = None
        model.context.decide.return_value = {"joint": self.prior}
        self.assertIs(model.decide([], self.crop)["joint"], self.prior)
        self.assertIsNone(te.Extent.learn(None, [], [], 7))
