import unittest

import numpy as np
import torch

from normal_parts.grid_context import SIZE, GridContext, calibrate, describe, split


class GridTests(unittest.TestCase):
    def test_calibration_excludes_the_current_residual(self):
        held = torch.randn(2, 7, 3, 4, 6)
        explicit = []
        for i in range(held.shape[1]):
            scale = (
                held[:, torch.arange(held.shape[1]) != i]
                .square()
                .mean(1)
                .clamp_min(0.04)
            )
            explicit.append((held[:, i].square() / scale).mean(-1))
        expected = torch.stack(explicit, 1).flatten(1).amax(1)
        torch.testing.assert_close(calibrate(held), expected)
        with self.assertRaises(ValueError):
            calibrate(held[:, :1])

    def test_constant_surface(self):
        image = np.full((640, 480, 3), 64, np.uint8)
        x = describe(image)
        self.assertEqual(x.shape, (SIZE, SIZE, 6))
        np.testing.assert_allclose(x[:, :, :3], 64, atol=0.001)
        np.testing.assert_allclose(x[:, :, 3:], 0, atol=0.001)

    def test_hidden_cells_cannot_predict_themselves(self):
        samples = (
            np.random.default_rng(42).normal(100, 30, (15, SIZE, SIZE, 6)).astype("f")
        )
        model = GridContext.learn(samples[:10], samples[10:], 7, steps=4)
        hidden = split()
        a = torch.from_numpy(samples[10:])
        b = a.clone()
        b[:, hidden] += 50
        first = model.residuals(a)
        second = model.residuals(b)
        for group in [hidden, ~hidden]:
            self.assertEqual(group.sum(), SIZE * SIZE // 2)
        prediction = first[0] - first[1]
        changed = second[0] - second[1]
        torch.testing.assert_close(prediction[:, hidden], changed[:, hidden])
        self.assertFalse(torch.allclose(prediction[:, ~hidden], changed[:, ~hidden]))
        self.assertTrue(torch.isfinite(model.fields(a)).all())
        torch.testing.assert_close(model.fields(a).flatten(1).amax(1), model.limit)

    def test_mean_and_masked_are_equal_for_zero_predictor(self):
        samples = np.random.default_rng(7).normal(size=(8, SIZE, SIZE, 6)).astype("f")
        model = GridContext.learn(samples, samples, 42, steps=0)
        for w in model.net.parameters():
            torch.nn.init.zeros_(w)
        spatial, masked = model.residuals(torch.from_numpy(samples))
        torch.testing.assert_close(spatial, masked)


class ContextArchiveTests(unittest.TestCase):
    def test_all_products_and_empty_mask_replay(self):
        import json
        from pathlib import Path

        from normal_parts.evidence_context_results import verify
        from normal_parts.logical_scan_results import summarize

        root = Path(__file__).resolve().parents[1]

        def archive(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        previous = verify(archive("evidence_context"), root)
        grid = archive("grid_context")
        sets = archive("set_context")
        self.assertEqual(grid.keys(), previous.keys())
        self.assertEqual(sets.keys(), previous.keys())
        for product, pairs in previous.items():
            self.assertEqual(grid[product].keys(), pairs.keys())
            self.assertEqual(sets[product].keys(), pairs.keys())
            for seed, rows in pairs.items():
                observations = sets[product][seed]
                choices = observations["methods"]
                self.assertEqual(set(choices), {"position", "peers", "scene", "all"})
                self.assertEqual(
                    observations["chosen"],
                    min(choices, key=lambda k: choices[k]["held_mean"]),
                )
                self.assertEqual(
                    observations["logical"],
                    sum(k.startswith("logical_anomalies/") for k in rows),
                )
                for result in choices.values():
                    self.assertLessEqual(result["points"], observations["any_center"])
                    self.assertLessEqual(
                        result["detected_points"],
                        min(result["points"], result["detected"]),
                    )
                    self.assertTrue(0 <= result["logical_auroc"] <= 1)
                comparisons = grid[product][seed]
                self.assertEqual(
                    comparisons["masked"]["possible"],
                    comparisons["spatial"]["possible"],
                )
                for run in comparisons.values():
                    for group in ("logical_anomalies", "structural_anomalies"):
                        self.assertLessEqual(
                            run["pointing"][group], run["possible"][group]
                        )
                        self.assertLessEqual(
                            run["possible"][group], run["report"][group]["defects"]
                        )
                    adjusted = run["excluded_changes"]
                    self.assertLessEqual(run["limits"][0], run["limits"][1] + 1e-5)
                    self.assertEqual(
                        summarize(rows | adjusted), run["excluded_fallback"]
                    )
                    for key, (t, h, p) in adjusted.items():
                        truth, hits, pred = run["changes"][key]
                        self.assertEqual(truth, t)
                        self.assertTrue(h <= hits and p - h <= pred - hits)
                    for key, (t, h, p) in run["changes"].items():
                        self.assertEqual(rows[key], [t, 0, 0])
                        self.assertTrue(0 <= h <= min(t, p) and p > 0)
                    self.assertEqual(summarize(rows | run["changes"]), run["fallback"])
