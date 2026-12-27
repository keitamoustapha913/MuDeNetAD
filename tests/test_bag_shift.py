import unittest

import numpy as np

from normal_parts.bag_flow import Inventory
from normal_parts.bag_shift import adjust, match


class ShiftTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).uniform(1, 150, (10, 4, 4, 6)).astype("f")

    def test_gain_invariance(self):
        gains = np.array([0.99, 1.0, 1.02] * 2, "f")
        np.testing.assert_allclose(
            adjust(self.x, "balance"), adjust(self.x * gains, "balance"), rtol=1e-6
        )

    def test_center_invariance(self):
        np.testing.assert_allclose(
            adjust(self.x, "center"), adjust(self.x + 10, "center"), atol=3e-5
        )

    def test_reference_agreement(self):
        old = Inventory.fit(self.x[:6]).evaluate(self.x[6:])
        scores, fixed = match(self.x[:6], self.x[6:], "raw")
        np.testing.assert_allclose(old["free_once_in"].mean((1, 2)), scores)
        np.testing.assert_allclose(old["fixed"], fixed, rtol=1e-6)

    def test_query_is_independent(self):
        for mode in ("raw", "center", "balance", "gray"):
            a, _ = match(self.x[:6], self.x[6:], mode)
            b, _ = match(self.x[:6], self.x[6:7], mode)
            np.testing.assert_allclose(a[:1], b)

    def test_components_fit_only_on_reference(self):
        from normal_parts.bag_shift import principal

        line = np.arange(64, dtype="f").reshape(4, 4, 4, 1) * np.arange(1, 7, dtype="f")
        a, b = principal(line, self.x, 0.95)
        other, c = principal(line, self.x[:1], 0.95)
        self.assertEqual(a.shape[-1], 1)
        np.testing.assert_array_equal(a, other)
        np.testing.assert_allclose(b[:1], c)

    def test_invalid_variance(self):
        from normal_parts.bag_shift import principal

        with self.assertRaises(ValueError):
            principal(self.x, self.x, 1.1)

    def test_archive_repeats_prior_alarms(self):
        import json
        from pathlib import Path

        from normal_parts.bag_shift_results import summarize

        prior = json.loads(Path("normal_parts_bag_gate.json").read_text())
        data = json.loads(Path("normal_parts_bag_shift_full.json").read_text())
        self.assertEqual(len(list(summarize(data))), 6)
        for name, d in data.items():
            for seed in ("42", "7"):
                self.assertEqual(
                    d["raw"][seed], prior[name]["1_" + seed + "_free_once_in"]
                )

    def test_gain_control_and_original_thresholds(self):
        import json
        from pathlib import Path

        from normal_parts.bag_gain import perturb

        adjusted = adjust(perturb(self.x), "balance")
        for group in np.split(adjusted, 4):
            np.testing.assert_allclose(group, adjusted[: len(self.x)], rtol=1e-6)
        probe = json.loads(Path("normal_parts_bag_gain.json").read_text())
        full = json.loads(Path("normal_parts_bag_shift_full.json").read_text())
        self.assertEqual(full.keys(), probe.keys())
        for name, d in probe.items():
            self.assertEqual(d.keys(), full[name].keys())
            for mode, row in d.items():
                self.assertAlmostEqual(
                    row["threshold"], full[name][mode]["validation"][-1], places=6
                )
