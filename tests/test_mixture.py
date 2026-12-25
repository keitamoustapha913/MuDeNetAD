import unittest

import numpy as np
import torch

from normal_parts.mixture import Balance, Mixture, coherence, colors


class MixtureTests(unittest.TestCase):
    def test_equal_counts_but_different_spatial_support(self):
        mask = np.ones((24, 24), bool)
        x, y = np.indices(mask.shape)
        block = np.eye(2)[(x >= 12).astype(int).ravel()]
        scattered = np.eye(2)[((x + y) % 2).ravel()]
        np.testing.assert_array_equal(block.mean(0), scattered.mean(0))
        self.assertTrue((coherence(mask, block) > coherence(mask, scattered)).all())

    def test_requires_both_a_deficit_and_an_excess(self):
        normal = np.array([[0.2, 0.3, 0.2], [0.4, 0.4, 0.3], [0.3, 0.5, 0.3]])
        b = Balance.calibrate(normal)
        for row in normal:
            self.assertFalse(b.substitution(row))
        self.assertFalse(b.substitution([0.01, 0.4, 0.2]))
        self.assertFalse(b.substitution([0.3, 0.6, 0.3]))
        self.assertTrue(b.substitution([0.01, 0.6, 0.3]))

    def test_black_pixels_and_constant_images(self):
        blank = np.zeros((4, 40, 40, 3), np.uint8)
        m = np.ones((10, 10), bool)
        self.assertTrue(np.isfinite(colors(blank[0])).all())
        self.assertIsNone(Mixture.learn(blank, blank, m, 42))

    def test_fit_uses_only_normal_examples_and_restores_rng(self):
        images = np.random.default_rng(42).integers(
            256, size=(12, 48, 48, 3), dtype=np.uint8
        )
        mask = np.ones((12, 12), bool)
        mask[:2] = False
        state = torch.random.get_rng_state()
        model = Mixture.learn(images[:8], images[8:], mask, 7, steps=4)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for image in images:
            self.assertIsNone(model.predict(image))
        model.balance = Balance(np.ones(4), np.zeros(4))
        out = model.predict(images[0])
        self.assertEqual(out.shape, images.shape[1:3])
        self.assertFalse(out[0].any())
        self.assertTrue(out[-1].all())


class MixtureResultsTests(unittest.TestCase):
    def test_isolated_controls_and_full_recounts(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_view_benchmark_results.json").read_text()
        )
        data = json.loads((root / "normal_parts_mixture_results.json").read_text())
        self.assertEqual(summarize(data["runs"]), data["summary"])
        product = "breakfast_box"
        key = "logical_anomalies/006"
        for seed in ("42", "7"):
            previous = baseline["runs"][product][seed]
            new = data["runs"][product][seed]
            controls = data["controls"][seed]
            for control in controls.values():
                self.assertIn(key, control["alerts"])
                self.assertEqual(
                    control["silent"],
                    [k for k in control["alerts"] if not previous["counts"][k][1]],
                )
            self.assertTrue(
                all(
                    k.startswith("logical_anomalies/")
                    for k in controls["paired"]["alerts"]
                )
            )
            self.assertIn("structural_anomalies/063", controls["deficit"]["silent"])
            self.assertEqual(
                new["results"]["structural_anomalies"],
                previous["results"]["structural_anomalies"],
            )
            self.assertEqual(new["results"]["logical_anomalies"]["zero_overlap"], 0)
            changed = [
                k for k, v in previous["counts"].items() if v != new["counts"][k]
            ]
            self.assertEqual(changed, [key] if seed == "42" else [])
            self.assertEqual(changed, controls["paired"]["silent"])
