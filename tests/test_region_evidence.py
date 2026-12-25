import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.region_evidence import RegionEvidence, describe, eligible, parts
from normal_parts.shared_inventory import SharedInventory


class RegionEvidenceTests(unittest.TestCase):
    def test_coherent_chroma_differs_from_cancelling_color_changes(self):
        delta = np.tile(np.float32([20, 0, -20]), (32, 1))
        score = np.ones(32, "f")
        spread = np.full(32, 7, "f")
        same = describe(score, delta, spread, 1)
        delta[::2] *= -1
        mixed = describe(score, delta, spread, 1)
        self.assertAlmostEqual(same[7], mixed[7])
        self.assertGreater(same[5], mixed[5])
        self.assertTrue(np.isfinite(describe(score, delta * 0, spread * 0, 1)).all())

    def test_exclude_moving_patches_and_background(self):
        image = np.ones((70, 90), "f")
        image[:5] = 0
        atlas = SimpleNamespace(
            anchor=(40, 30), extent=np.array([5, 6]), displacement=np.array([2, 4])
        )
        valid = eligible(SimpleNamespace(template=image, atlases=[atlas]))
        self.assertFalse(valid[:5].any())
        self.assertFalse(valid[30, 40])
        self.assertTrue(valid[60, 70])

    def test_components_and_inverse_registration(self):
        base = np.zeros((50, 50), "f")
        base[5:9, 7:12] = 0.8
        base[20:40, 20:30] = 0.95
        base[2:4, 1:3] = 1
        valid = np.ones_like(base, bool)
        blank = np.zeros((*base.shape, 3), "f")
        items = list(parts(base, valid, blank, blank))
        self.assertEqual(len(items), 2)
        detector = RegionEvidence(None, valid, 1)
        with (
            patch(
                "normal_parts.region_evidence.observations",
                return_value=iter([((3, -2), items)]),
            ),
            patch("normal_parts.region_evidence.scores", return_value=[1, 2]),
        ):
            mask = detector.predict(None, None)
        expected = np.zeros_like(valid)
        expected[22:42, 17:27] = True
        np.testing.assert_array_equal(mask, expected)

    def test_calibration_and_seed_isolation(self):
        model = SimpleNamespace(template=np.ones((32, 32)), atlases=[])
        a, b = np.zeros(13, "f"), np.ones(13, "f")
        state = torch.get_rng_state()
        with (
            patch(
                "normal_parts.region_evidence.observations",
                return_value=[(None, [(None, None, a)])],
            ),
            patch("normal_parts.region_evidence.examples", return_value=([a], [b])),
            patch(
                "normal_parts.region_evidence.scores",
                side_effect=[np.array([3]), np.array([2]), np.array([1, 5, 8])],
            ),
        ):
            fitted = RegionEvidence.learn(model, [], [], 42)
        self.assertEqual(fitted.limit, 5)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        model.template *= 0
        self.assertIsNone(RegionEvidence.learn(model, [], [], 42))

    def test_existing_decisions_and_ablation_take_precedence(self):
        model = SharedInventory.__new__(SharedInventory)
        model.edge_repair = None
        model.variant = Mock()
        model.region_evidence = Mock()
        model.region_evidence.predict.return_value = np.ones((2, 2), bool)
        model.primary = Mock()
        for score, events in [(np.ones((2, 2)), []), (np.zeros((2, 2)), ["conflict"])]:
            model.primary.return_value = (score, events)
            self.assertIs(model.predict(None), model.primary.return_value)
        model.primary.return_value = (np.zeros((2, 2)), [])
        model.neural_surface = False
        self.assertIs(model.predict(None), model.primary.return_value)
        model.region_evidence.predict.assert_not_called()
        model.neural_surface = True
        self.assertEqual(model.predict(None)[1], ["region_evidence"])

    def test_archived_masks_and_miss_counts(self):
        import json
        from pathlib import Path

        folder = Path(__file__).resolve().parents[1]
        audit = json.loads((folder / "normal_parts_region_results.json").read_text())
        previous = json.loads((folder / audit["baseline"]).read_text())
        for seed, run in audit["runs"].items():
            baseline = previous["runs"][audit["category"]][seed]
            self.assertEqual(run["baseline_sha256"], baseline["png_sha256"])
            counts = baseline["counts"].copy()
            self.assertEqual(list(run["changes"]), ["logical_anomalies/098"])
            for key, (old, new, _) in run["changes"].items():
                self.assertEqual(counts[key], old)
                self.assertEqual(old[2], new[2])
                self.assertEqual(old[1], 0)
                self.assertGreater(new[0], 0)
                counts[key] = new
            for group, result in run["results"].items():
                rows = [
                    v
                    for k, v in counts.items()
                    if group == "combined" or k.startswith(("good/", group + "/"))
                ]
                h, p, t = map(sum, zip(*rows))
                individual = [2 * a / (b + c) for a, b, c in rows if c]
                self.assertAlmostEqual(result["dice"], 2 * h / (p + t))
                self.assertAlmostEqual(
                    result["macro_anomaly_dice"], np.mean(individual)
                )
                self.assertEqual(result["zero_overlap"], individual.count(0))
            for i, t, p, h, missed, inside, outside, rest, extra in run[
                "extent_diagnostic"
            ]["conflict_rows"]:
                self.assertEqual(counts[f"logical_anomalies/{i:03d}"], [h, p, t])
                self.assertEqual(missed, inside + outside + rest)
                self.assertEqual(missed, t - h)
                self.assertEqual(extra, p - h)
