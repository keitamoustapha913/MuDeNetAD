import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.integrate import quad

from normal_parts.context_views import ContextViews
from normal_parts.link_evidence import evidence, held_out


class LinkEvidenceTests(unittest.TestCase):
    def test_exact_mixture_integral(self):
        for p in ([0.9], [0.8, 0.2], [0.1, 0.2, 0.7, 0.9, 0.8]):
            p = np.array(p)
            mixture = quad(lambda r, p=p: np.prod((1 - r) * p + r / 3), 0, 1)[0]
            self.assertAlmostEqual(evidence(np.log(p), 3), np.log(np.prod(p) / mixture))
        self.assertEqual(evidence(np.full(100, -np.log(3)), 3), 0)
        self.assertLess(evidence([-1e4] * 400, 3), 0)
        self.assertGreater(evidence([-0.001] * 300 + [-7], 3), 0)
        for bad in ([], [1], [np.nan], [-np.inf]):
            with self.assertRaises(ValueError):
                evidence(bad, 3)

    def test_each_example_excluded_once(self):
        x = np.arange(29)
        y = x % 3

        def fit(values, labels, seed):
            np.testing.assert_array_equal(values % 3, labels)
            return values

        def predict(train, test, labels):
            self.assertFalse(np.intersect1d(train, test).size)
            self.assertEqual(len(train) + len(test), len(x))
            return test

        with (
            patch("normal_parts.link_evidence.ViewNet.fit", side_effect=fit),
            patch("normal_parts.link_evidence.likelihood", side_effect=predict),
        ):
            np.testing.assert_array_equal(held_out(x, y, 42), x)
        with self.assertRaises(ValueError):
            held_out(x, y, 42, folds=1)

    def test_selection_does_not_depend_on_validation_labels(self):
        y = np.arange(40) % 2
        x = np.zeros((40, 1, 24, 24, 3), np.uint8)
        x[y == 1, 0, :12] = 200
        context = np.eye(2)[y]
        state = torch.random.get_rng_state()
        with patch("normal_parts.context_views.feature_modes", return_value=y):
            model = ContextViews.learn(
                np.zeros((1, 2)), 8, x, context, x, context[::-1], 42, cross_fit=True
            )
        self.assertEqual(model.accuracy, [0])
        self.assertEqual(list(model.networks), [0])
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_observed_selection_on_real_images(self):
        root = Path(__file__).resolve().parents[1]
        audit = json.loads(
            (root / "normal_parts_link_evidence_results.json").read_text()
        )
        baseline = json.loads(
            (root / "normal_parts_view_benchmark_results.json").read_text()
        )
        self.assertEqual(
            set(audit), {"juice_bottle", "breakfast_box", "splicing_connectors"}
        )
        for product, runs in audit.items():
            self.assertEqual(set(runs), {"42", "7"})
            for seed, record in runs.items():
                expected = baseline["runs"][product][seed]["view_prediction"]
                for control in ("original", "rotated", "shuffled"):
                    roles = record[control]["roles"]
                    chosen = [j for j, r in enumerate(roles) if r["log_ratio"] > 0]
                    self.assertEqual(
                        chosen, [] if control == "shuffled" else expected["links"]
                    )
                    if control == "original":
                        for j in chosen:
                            self.assertEqual(roles[j]["test_errors"], 0)
                        if product == "juice_bottle":
                            other = roles[1 - chosen[0]]
                            self.assertGreater(other["original_accepts"]["16"], 0)
                            self.assertEqual(other["test_errors"], 3)
