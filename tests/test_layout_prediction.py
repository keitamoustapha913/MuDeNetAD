import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.landmark_inventory import LandmarkInventory
from normal_parts.layout_prediction import LayoutPrediction, PooledCompletion
from normal_parts.layout_prediction_check import shuffle
from normal_parts.set_completion import hide_one


class LayoutTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(16)
        self.fixed = (
            np.array([[10, 10], [50, 20], [90, 15]]) + rng.normal(size=(120, 1, 2)) * 3
        )
        self.free = rng.uniform(0, 100, (120, 3, 2))

    def test_self_supervised_choice_and_isolated_seed(self):
        before = torch.random.get_rng_state()
        for points, expected in ((self.fixed, True), (self.free, False)):
            model = LayoutPrediction.fit(points[:80], 42)
            choice = model.select(points[80:])
            self.assertEqual(choice["fixed"], expected)
            self.assertEqual(choice["deletions"], 120)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_pooled_model_has_no_slot_order_and_repeats(self):
        visible, _ = hide_one(self.free[80:])
        first = PooledCompletion.fit(self.free[:80], 42, steps=10)
        other = PooledCompletion.fit(self.free[:80], 42, steps=10)
        np.testing.assert_array_equal(
            first.predict(visible), other.predict(visible[:, ::-1].copy())
        )

    def test_no_fixed_layout_on_tie_or_weaker_slot_prediction(self):
        model = LayoutPrediction(Mock(), Mock(), np.ones(2))
        for pooled, mean in [(1.0, 4.0), (2.0, 1.0), (0.5, 2.0)]:
            with patch.object(
                model,
                "errors",
                return_value={"slots": 1.0, "pooled": pooled, "mean": mean},
            ):
                self.assertFalse(model.select(self.fixed)["fixed"])
        with (
            patch.object(model, "errors", return_value={"slots": np.nan}),
            self.assertRaises(ValueError),
        ):
            model.select(self.fixed)

    def test_reject_incomplete_or_nonfinite_sets(self):
        for points in (
            self.fixed[:0],
            self.free[:, :1],
            self.fixed[:, :, 0],
            self.fixed * np.nan,
        ):
            with self.assertRaises(ValueError):
                LayoutPrediction.fit(points, 42)
        model = LayoutPrediction(Mock(centers=np.zeros((3, 2))), Mock(), np.ones(2))
        with self.assertRaises(ValueError):
            model.select(self.fixed[:, :2])

    def test_shuffle_preserves_pairs_and_changes_groups(self):
        mixed = shuffle(self.free, np.random.default_rng(2))
        self.assertEqual(
            sorted(map(tuple, mixed.reshape(-1, 2))),
            sorted(map(tuple, self.free.reshape(-1, 2))),
        )
        self.assertFalse(np.array_equal(self.free, mixed))

    def test_learned_choice_replaces_agreement_threshold(self):
        class Detector:
            count = 3

            def locate(self, image):
                return np.vstack([image, [0.0, 0.0]]), np.array([3.0, 3.0, 3.0, -4.0])

        for poses, expected in ((self.fixed, True), (self.free, False)):
            original = LandmarkInventory.learn(Detector(), poses)
            self.assertEqual(original.fixed, expected)
            override = LandmarkInventory.learn(Detector(), poses, fixed=not expected)
            self.assertEqual(override.fixed, not expected)
            self.assertEqual(original.agreement, override.agreement)
            np.testing.assert_array_equal(original.centers, override.centers)


class SurplusTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((8, 8, 3), np.uint8)
        self.surplus = np.zeros((8, 8), bool)
        self.surplus[:3, :3] = True
        self.damage = self.surplus[::-1].copy()

    def test_only_disjoint_damage_returns_to_identity_model(self):
        from normal_parts.shared_inventory import resolve_surplus

        identity = Mock()
        identity.refine.return_value = (self.surplus, False)
        result, events = resolve_surplus(
            self.image, self.surplus, self.damage, identity
        )
        self.assertEqual(events, ["extra"])
        np.testing.assert_array_equal(result, self.surplus)
        identity.refine.assert_called_once_with(self.image, self.surplus, single=True)
        self.damage[2, 2] = True
        result, events = resolve_surplus(
            self.image, self.surplus, self.damage, identity
        )
        self.assertEqual(events, ["zone_damage"])
        np.testing.assert_array_equal(result, self.damage)
        self.assertEqual(identity.refine.call_count, 1)

    def test_disjoint_prediction_can_still_be_an_insertion(self):
        from normal_parts.shared_inventory import resolve_surplus

        identity = Mock()
        insertion = self.surplus.copy()
        insertion[0] = False
        identity.refine.return_value = (insertion, True)
        result, events = resolve_surplus(
            self.image, self.surplus, self.damage, identity
        )
        self.assertEqual(events, ["zone_identity"])
        np.testing.assert_array_equal(result, insertion)

    def test_empty_surplus_cannot_suppress_damage(self):
        from normal_parts.shared_inventory import resolve_surplus

        result, events = resolve_surplus(
            self.image, self.surplus & False, self.damage, None
        )
        self.assertEqual(events, ["zone_damage"])
        np.testing.assert_array_equal(result, self.damage)

    def test_primary_path_requires_enabled_single_surplus_and_relations(self):
        from normal_parts.shared_inventory import SharedInventory

        detector = SharedInventory.__new__(SharedInventory)
        detector.mobile = None
        detector.support = Mock()
        detector.zone_surface = Mock()
        detector.zone_surface.predict.return_value = self.damage
        detector.support.predict.return_value = (self.surplus, 0, 1)
        self.assertEqual(detector.primary(self.image)[1], ["zone_damage"])
        detector.respect_surplus = True
        self.assertEqual(detector.primary(self.image)[1], ["extra"])
        self.assertEqual(
            detector.primary(self.image, relations=False)[1], ["zone_damage"]
        )
        detector.support.predict.return_value = (self.surplus, 1, 0)
        self.assertEqual(detector.primary(self.image)[1], ["zone_damage"])
        detector.support.predict.return_value = (self.surplus, 0, 2)
        self.assertEqual(detector.primary(self.image)[1], ["extra", "extra"])


class ArchiveTests(unittest.TestCase):
    def test_layout_digests_and_surplus_recount(self):
        import json
        from pathlib import Path

        folder = Path(__file__).resolve().parents[1]
        previous = json.loads(
            (folder / "normal_parts_unified_results.json").read_text()
        )
        archive = json.loads((folder / "normal_parts_layout_results.json").read_text())
        self.assertEqual(
            archive["options"], {**previous["options"], "predict_layout": True}
        )
        self.assertEqual(archive["layout"].keys(), previous["runs"].keys())
        for product, runs in previous["runs"].items():
            for seed, ref in runs.items():
                record = archive["layout"][product][seed]
                full = record["integrated"]
                self.assertEqual(full["png_sha256"], ref["png_sha256"])
                self.assertEqual(full["verified_images"], ref["test_images"])
                self.assertEqual(full["method"], ref["method"])
                errors = full["validation"]
                self.assertEqual(
                    full["fixed"],
                    errors["slots"] < min(errors["pooled"], errors["mean"]),
                )
                self.assertFalse(record["shuffled"]["fixed"])
                for key in (
                    "original",
                    "11",
                    "123",
                    "2026",
                    "quarter_turn",
                    "reordered",
                ):
                    self.assertEqual(record[key]["fixed"], full["fixed"])
                for k, v in errors.items():
                    self.assertAlmostEqual(
                        record["original"]["validation"][k], v, delta=0.001
                    )
        for seed in ("42", "7"):
            ref = previous["runs"]["pushpins"][seed]
            run = archive["surplus"][seed]
            counts = ref["counts"].copy()
            self.assertEqual(
                run["results"]["structural_anomalies"],
                ref["results"]["structural_anomalies"],
            )
            self.assertEqual(
                set(run["changes"]), {k for k, v in run["overlap"].items() if v == 0}
            )
            for k, (before, after, event) in run["changes"].items():
                self.assertEqual(counts[k], before)
                self.assertEqual(before[0], 0)
                self.assertGreater(after[0], 0)
                self.assertEqual(before[2], after[2])
                counts[k] = after
            for group, row in run["results"].items():
                parts = [
                    v
                    for k, v in counts.items()
                    if group == "combined" or k.split("/")[0] in ("good", group)
                ]
                hits, pred, fg = map(sum, zip(*parts))
                self.assertAlmostEqual(row["dice"], 2 * hits / (pred + fg))
                self.assertAlmostEqual(
                    row["macro_anomaly_dice"],
                    np.mean([2 * h / (p + t) for h, p, t in parts if t]),
                )
                self.assertEqual(
                    row["zero_overlap"], sum(not h and t > 0 for h, p, t in parts)
                )
