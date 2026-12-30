import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.inventory_context import InventoryContext, JointVacancy, Visibility
from normal_parts.inventory_context_results import metrics
from normal_parts.read_report import read_report
from normal_parts.role_mass import Assignment


class ContextTests(unittest.TestCase):
    def test_permutation_and_local_control(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.rand(4, 6, 2)
            permutation = [4, 5, 0, 2, 1, 3]
            for flag in (True, False):
                model = InventoryContext(flag)
                torch.testing.assert_close(
                    model(x[:, permutation]), model(x)[:, permutation]
                )
                other = x.clone()
                other[:, 1:] = 0
                effect = (model(x)[:, 0] - model(other)[:, 0]).abs().max()
                if flag:
                    self.assertGreater(effect.item(), 0)
                else:
                    self.assertEqual(effect.item(), 0)

    def test_deterministic_training_and_calibration(self):
        x = np.random.default_rng(42).random((20, 4, 2)).astype("f")
        original = x.copy()
        state = torch.get_rng_state()
        a, b = [InventoryContext.fit(x, 7, steps=6) for _ in range(2)]
        torch.testing.assert_close(state, torch.get_rng_state())
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(a.score(x[0]), b.score(x[0]))
        self.assertGreaterEqual(a.limit(x), 0)
        self.assertTrue(all((a.score(sample) <= a.limit(x)).all() for sample in x))
        with self.assertRaises(ValueError):
            a.limit([])

    def test_coverage_counts_only_observed_support(self):
        labels = np.uint8([[1, 1, 2, 2]])
        a = Assignment(labels, np.array([2.0, 2.0]), 1, 1)
        mass = Mock(assignments={"learned": a}, seen=np.ones((2, 1, 4), bool))
        model = Visibility.from_mass(mass)
        result = model.describe(np.array([1, 0]), np.array([[0, 1, 1, 0]], "f"))
        np.testing.assert_allclose(result, [[1, 1], [0, 0.5]])

    def test_decisions_are_strict_and_preserve_prior(self):
        scan = Mock()
        scan.masks.return_value = {"spatial": (None, [1])}
        mass = Mock()
        mass.masks.return_value = {"learned": (None, [])}
        mass.footprints.return_value = {"repeat": np.eye(3)}
        mass.features.return_value = (None, None)
        net = Mock()
        net.score.return_value = np.array([1.0, 0.0, 1.5])
        policy = JointVacancy(scan, mass, None, Mock(), {"joint": net}, {"joint": 1.0})
        result = policy.predict(
            None, {"validation": {"joint": 0.5}, "scan": {}, "mass": {}}
        )
        self.assertEqual(result["joint"][1], [1, 2])
        self.assertEqual(result["joint_validation"][1], [0, 1, 2])
        self.assertEqual(result["prior"][1], [1])

    def test_clean_pixels_and_structural_alarms(self):
        data = {
            "logical_anomalies/a": {"foreground": 5, "prior": [4, 5, []]},
            "good/a": {"foreground": 0, "prior": [0, 6, []]},
            "structural_anomalies/a": {"foreground": 7, "prior": [7, 7, []]},
        }
        result = metrics(data, "prior")
        self.assertEqual(result["dice"], 0.5)
        self.assertEqual(result["mean"], 0.8)
        self.assertEqual(result["clean"], 1)
        self.assertEqual(result["structural"], 1)


class ArchiveTests(unittest.TestCase):
    def test_refits_and_decision_controls(self):
        import json
        from pathlib import Path

        from normal_parts.inventory_context_results import report

        root = Path(__file__).resolve().parents[1]

        def load(label):
            return json.loads(
                (root / f"normal_parts_{label}_results.json").read_text()
            )["pushpins"]

        records = read_report(root / "normal_parts_inventory_context_results.json.xz")[
            "pushpins"
        ]
        mass = load("role_mass")
        structures = load("structure_scan")
        self.assertEqual(set(records), {"42", "7"})
        for seed, record in records.items():
            self.assertTrue(record["usable"])
            conditions = record["conditions"]
            self.assertEqual(set(conditions), {"0", "8", "10", "12"})
            for percent, result in conditions.items():
                images = result["images"]
                self.assertEqual(set(images), set(mass[seed]["original"]["images"]))
                if percent in ("0", "10"):
                    mode = "original" if percent == "0" else "shifted"
                    original = mass[seed][mode]["images"]
                    fallback = structures[seed][mode]["aligned"]
                    for key, row in images.items():
                        expected = fallback.get(
                            key, original[key].get("repeat", [0, 0])
                        )
                        self.assertEqual(row["prior"][:2], expected[:2])
                        self.assertEqual(row["foreground"], original[key]["foreground"])
                for key, row in images.items():
                    for name in ("local", "joint"):
                        self.assertTrue(
                            set(row["prior"][2])
                            <= set(row[name][2])
                            <= set(row[name + "_validation"][2])
                        )
                    if percent == "0" or not key.startswith("logical_anomalies/"):
                        self.assertEqual(row["prior"], row["joint"])
                summary = report(images)
                self.assertEqual(summary["joint"]["logical"], 91)
                self.assertEqual(summary["without_largest"]["joint"]["logical"], 86)
                self.assertGreater(summary["joint"]["dice"], 0.80)
                if percent != "0":
                    self.assertGreater(
                        summary["joint"]["dice"], summary["local"]["dice"]
                    )
                    self.assertGreater(
                        summary["joint"]["mean"], summary["prior"]["mean"]
                    )
                if percent == "10":
                    self.assertLess(summary["without_largest"]["joint"]["dice"], 0.80)
                    self.assertGreater(
                        summary["joint_validation"]["clean"], summary["joint"]["clean"]
                    )
