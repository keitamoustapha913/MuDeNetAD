"""Normal-only calibration and geometric invariants of the completion head."""

import unittest

import numpy as np
import torch

from normal_parts.completion_gate import CompletionGate


class TestCompletionGate(unittest.TestCase):
    def test_disagreement_changes_prediction(self):
        # The third estimate alternately corroborates the first and second.
        x = np.array([[[0, 0], [10, 0], [1, 0]], [[0, 0], [10, 0], [9, 0]]])
        y = np.array([[0, 0], [10, 0]])
        state = torch.get_rng_state()
        model = CompletionGate.fit(x, y)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        predicted = model.predict(x)
        fixed = CompletionGate.fit(x, y, adaptive=False)
        self.assertLess(
            np.linalg.norm(predicted - y), np.linalg.norm(fixed.predict(x) - y)
        )
        np.testing.assert_array_equal(predicted, CompletionGate.fit(x, y).predict(x))
        shift = np.array([[[30, -15]], [[-8, 20]]])
        np.testing.assert_allclose(
            model.predict(x + shift), predicted + shift[:, 0], atol=1e-5
        )
        np.testing.assert_allclose(model.predict(-x), -predicted, atol=1e-5)
        self.assertTrue((predicted >= x.min(1)).all() and (predicted <= x.max(1)).all())

    def test_invalid_inputs(self):
        x = np.zeros((2, 3, 2))
        y = np.zeros((2, 2))
        for bad in (x[:0], x[:, :1], x[:, :, 0], x + np.nan):
            with self.assertRaises(ValueError):
                CompletionGate.fit(bad, y)
        with self.assertRaises(ValueError):
            CompletionGate.fit(x, y, steps=0)
        np.testing.assert_array_equal(CompletionGate.fit(x, y, steps=1).predict(x), y)

    def test_held_photographs_and_previous_camera_control(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        old = json.loads((root / "normal_parts_role_camera_results.json").read_text())
        data = json.loads(
            (root / "normal_parts_completion_gate_results.json").read_text()
        )
        self.assertEqual(data.keys(), old.keys())
        for product, runs in data.items():
            self.assertEqual(set(runs), {"42", "7"})
            for seed, record in runs.items():
                previous = old[product][seed]
                for trial in record.values():
                    self.assertEqual(trial["deletions"], previous["deletions"])
                    errors = trial["validation"]
                    choice = min(errors, key=errors.get)
                    for key in ("detected", "translated"):
                        if key in trial:
                            scores = trial[key]
                            self.assertEqual(scores[choice], scores["crossfit"])
                key = "visual" if previous["switch"] else "previous"
                self.assertAlmostEqual(
                    previous["translated"][key],
                    record["shifted"]["translated"]["policy"],
                    places=5,
                )
        for seed in ("42", "7"):

            def average(setting, reference, method, seed=seed):
                return np.mean(
                    [r[seed][setting][reference][method] for r in data.values()]
                )

            self.assertLess(
                average("shifted", "translated", "adaptive"),
                average("shifted", "translated", "fixed"),
            )
            self.assertGreater(
                average("original", "detected", "adaptive"),
                average("original", "detected", "policy"),
            )
