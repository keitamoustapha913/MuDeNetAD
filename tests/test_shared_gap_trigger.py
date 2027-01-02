import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_gap_trigger as gate


class TriggerTest(unittest.TestCase):
    def setUp(self):
        self.zone = np.ones((41, 41), bool)
        self.ref = gate.Reference(self.zone, np.array([2, 4, 8], "f"), 8)
        self.signals = np.zeros((3, 41, 41), "f")
        self.empty = np.zeros_like(self.zone)
        self.one = self.empty.copy()
        self.one[20, 20] = True

    def test_features_normalize_each_scale_and_preserve_local_context(self):
        self.signals[:, 20, 20] = self.ref.limits
        rows = gate.local(self.signals, self.ref)
        self.assertEqual(rows.shape, (9, 41, 41))
        np.testing.assert_array_equal(rows[:3, 20, 20], 1)
        np.testing.assert_allclose(rows[3:6, 20, 20], 1 / 121)
        np.testing.assert_allclose(rows[6:, 20, 20], 1 / 961)

    def test_positive_bias_cannot_trigger_outside_measured_area(self):
        net = torch.nn.Linear(9, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.fill_(4)
        trigger = gate.Trigger(self.ref, net, 1, 1)
        self.signals[0, 20, 20] = 0.2
        for mask in trigger.masks(self.signals):
            np.testing.assert_array_equal(mask, self.one)

    def test_calibration_ignores_empty_views(self):
        scores = [np.array([x]) for x in (2.0, -np.inf, 4.0)]
        with (
            patch.object(gate, "fit", return_value=Mock()),
            patch.object(gate, "fields", return_value=(0, 0, 0)),
            patch.object(gate, "score", side_effect=scores),
        ):
            trigger = gate.Trigger.learn(self.ref, [0, 1], [2], 42)
        self.assertEqual(trigger.limit, 4)
        self.assertEqual(trigger.margin, 1)

    def test_no_examples_disables_gate(self):
        self.assertIsNone(gate.Trigger.learn(self.ref, [], [], 42))
        self.assertIsNone(gate.Detector.learn([], [], 7))

    def test_weak_signal_can_trigger_without_changing_strength(self):
        strength = np.full(self.zone.shape, 0.7, "f")
        model = gate.Extent(self.ref, Mock(), 0.4)
        with patch.object(gate, "probs", side_effect=lambda net, x: x[:, 2]):
            out = gate.segment(model, strength, self.zone, self.one)
        self.assertTrue(out[20, 20])
        self.assertFalse(out[0, 0])
        np.testing.assert_array_equal(strength, np.full_like(strength, 0.7))

    def test_only_new_gate_controls_inference(self):
        model = gate.Extent(self.ref, None, None)
        trigger = Mock()
        trigger.masks.return_value = self.one, self.one
        detector = gate.Detector([(model, trigger)])
        with (
            patch.object(gate, "fields", return_value=(self.signals, self.zone, 8)),
            patch.object(model, "options", return_value={"joint": self.empty}) as old,
        ):
            pred = detector.predict(None, self.empty)
            old.assert_not_called()
            rows = detector.options(None, self.empty)
            np.testing.assert_array_equal(pred, self.one)
            np.testing.assert_array_equal(pred, rows["joint"])
            self.assertFalse(rows["agreement"].any())
            self.assertFalse(self.empty.any())

    def test_keep_existing_warnings_and_handle_missing_gate(self):
        model = Mock()
        model.options.return_value = {"joint": self.one}
        detector = gate.Detector([(model, None)])
        np.testing.assert_array_equal(detector.predict(None, self.zone), self.zone)
        model.options.assert_not_called()
        np.testing.assert_array_equal(detector.predict(None, self.empty), self.one)

    def test_synthetic_challenge_excludes_training_and_validation(self):
        from normal_parts import shared_gap_trigger_report as report

        roots = [Mock() for _ in range(5)]
        for root in roots:
            root.glob.return_value = list(reversed(range(103)))
        trigger = Mock()
        model = gate.Detector([(Mock(), trigger)])

        def replay(roots, seed, cache, archive, base, fit):
            for _ in roots:
                fit("train", "validation", seed)

        with (
            patch.object(report, "evaluate", side_effect=replay),
            patch.object(
                report.Detector, "learn", side_effect=[None, model, None, None, None]
            ),
            patch.object(report, "baseline_limit", return_value=1.1),
            patch.object(report, "challenge") as challenge,
        ):
            report.run(roots, 42)
        challenge.assert_called_once_with(trigger, list(range(96, 103)), 42, 1.1)
        roots[1].glob.assert_called_once_with("train/good/*.png")

    def test_repeated_training_and_rng_isolation(self):
        from normal_parts.shared_gap_extent import fields

        images = []
        for i in [3, 4, 5]:
            image = np.full((64, 64, 3), 200, "B")
            image[:12, :, 0] = 0
            image[:12, :, 1:] = 65
            image[10:12, :, 0] = 58
            image[20:40:2] += i
            images.append(image)
        ref = gate.Reference(np.ones((64, 64), bool), np.ones(3, "f"), 10)
        state = torch.get_rng_state()
        first = gate.fit(ref, images, 42)
        second = gate.fit(ref, images, 42)
        self.assertIsNotNone(first)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        signals, _, _ = fields(images[0], ref.zone)
        np.testing.assert_array_equal(
            gate.score(first, ref, signals), gate.score(second, ref, signals)
        )
