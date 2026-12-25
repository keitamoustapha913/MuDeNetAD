import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.join_extent import JoinDetector, JoinExtent, eligible, simulate
from normal_parts.join_extent_check import probe
from normal_parts.join_extent_results import audit


class JoinTests(unittest.TestCase):
    def test_synthetic_bounds_enclose_both_ends(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            samples = torch.ones(5, 2, 64)
            a, t, b = simulate(samples, 256)
        self.assertTrue(t.any())
        self.assertTrue((~t.any(1)).any())
        self.assertEqual(a.shape, (256, 3, 64))
        self.assertTrue((b[:, 0][t] <= -0.4999).all())
        self.assertTrue((b[:, 1][t] >= 0.4999).all())
        self.assertTrue(((b[:, 1] - b[:, 0])[t] >= 1.35 - 1e-5).all())
        self.assertTrue((samples == 1).all())

    def test_reject_short_or_absent_profiles(self):
        self.assertIsNone(JoinExtent.learn(None, 42))
        self.assertIsNone(JoinExtent.learn(Mock(section=slice(14, 46)), 42))

    def test_require_existing_alarm_and_majority_overlap(self):
        before = np.array([1, 1, 0, 0], bool)
        self.assertFalse(eligible(before, before))
        self.assertFalse(eligible(before, np.array([0, 1, 1, 1], bool)))
        self.assertFalse(eligible(~np.ones(4, bool), before))
        self.assertTrue(eligible(before, np.array([1, 1, 1, 0], bool)))

    def test_no_change_without_evidence(self):
        prior = Mock()
        prior.predict.return_value = np.zeros((8, 8), bool)
        model = JoinDetector(prior, Mock(), Mock())
        self.assertIs(model.predict(None), prior.predict.return_value)
        model.detector.locate.assert_not_called()

    def test_observed_width_control_uses_same_columns(self):
        def net(x):
            z = torch.ones_like(x)
            z[:, 1] = -0.5 * x[:, 0].clamp_min(1)
            z[:, 2] = 0.5 * x[:, 0].clamp_min(1)
            return z

        results = probe(net, torch.ones(2, 2, 48))
        for name in ("step", "overlap"):
            self.assertEqual(results[name]["alarms"], 4)
            self.assertAlmostEqual(results[name]["observed"], results[name]["learned"])

    def test_replay_rejects_mismatch_and_impossible_overlap(self):
        rows = {"a": [10, 8, 8]}
        with self.assertRaises(ValueError):
            audit(rows, {"images": {"a": [[10, 7, 8], {}]}})
        with self.assertRaises(ValueError):
            audit(rows, {"images": {"a": [[10, 8, 8], {"learned": [10, 4, 12]}]}})

    def test_padding_only_changes_overlap_targets(self):
        with torch.random.fork_rng(devices=[]):
            samples = torch.ones(5, 2, 64)

            def generate(margin):
                torch.manual_seed(42)
                return simulate(samples, 256, margin=margin)

            x, a, b = generate(0)
            y, c, d = generate(1)
        self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(b, d))
        overlap = (x[:, 0] > 1).any(1)
        self.assertTrue(overlap.any())
        self.assertTrue(torch.equal(c.sum(1) - a.sum(1), 2 * overlap))

    def test_archive_reconstructs_improvements_and_records_regressions(self):
        import json
        from pathlib import Path

        from normal_parts.join_extent_results import run

        root = Path(__file__).resolve().parents[1]
        summary = run(root)
        studies = json.loads(
            (root / "normal_parts_join_extent_results.json").read_text()
        )
        for product, pairs in summary["linked"].items():
            for seed, result in pairs.items():
                rows = studies[product][seed]["images"]
                changed = result["learned"]["changes"]
                self.assertEqual(len(changed), 4)
                self.assertTrue(
                    all(k.startswith("logical_anomalies/") for k in changed)
                )
                old = result["prior"]["logical_anomalies"]
                for key in ["learned", "refit_11", "refit_19", "refit_37"]:
                    metrics = result[key]["metrics"]["logical_anomalies"]
                    self.assertGreater(metrics["mean"], old["mean"])
                    self.assertGreater(metrics["dice"], old["dice"])

                def dice(t, h, p):
                    return 2 * h / (t + p)

                self.assertEqual(
                    sum(dice(*v) < dice(*rows[k][0]) for k, v in changed.items()),
                    int(seed == "42"),
                )
