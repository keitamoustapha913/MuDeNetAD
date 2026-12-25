import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.component_context import ComponentContext
from normal_parts.span_step import StepContext, features, perturb
from normal_parts.span_step_results import audit, replay


class SpanStepTests(unittest.TestCase):
    def test_signed_trace_distinguishes_return(self):
        x = torch.tensor(
            [[[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]], [[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]]]
        )
        self.assertTrue(torch.equal(*features(x, False)))
        self.assertFalse(torch.equal(*features(x)))
        x[:, 1] += 10
        self.assertEqual(features(x)[0, 1, -1], -1)

    def test_transient_examples_are_negative(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x, y = perturb(torch.zeros(5, 2, 31), 256)
        self.assertTrue(torch.equal(x[:, 1, -1] != 0, y.any(1)))
        self.assertTrue(((x[:, 1].abs().sum(1) > 0) & ~y.any(1)).any())
        self.assertEqual(set(y.sum(1).tolist()), {0.0, 3.0})

    def test_route_and_fallback(self):
        scan = Mock(route="linked")
        scan.detector.locate.return_value = (np.zeros((3, 2)), np.ones(3))
        ctx = ComponentContext(Mock(), None, scan)
        before = np.eye(4, dtype=bool)
        im = np.zeros((4, 4, 3))
        ctx.predictor.predict.return_value = before
        with (
            patch(
                "normal_parts.attachment_rank.AttachmentContext.learn", return_value=ctx
            ),
            patch("normal_parts.span_step.Step.learn") as learn,
        ):
            model = StepContext.learn([], [im])
            self.assertIs(model.predict(im), before)
            learn.return_value.predict.assert_not_called()
            ctx.predictor.predict.return_value = np.zeros_like(before)
            learn.return_value.predict.return_value = before
            self.assertIs(model.predict(im), before)
            scan.route = "partial"
            self.assertIsNone(StepContext.learn([], [im]).step)

    def test_reject_incomplete_or_invalid_counts(self):
        for images in ({}, {"k": [1, {}]}, {"k": [0, {"signed": [0, 1, 1]}]}):
            with self.assertRaises(ValueError):
                audit({"k": [0, 0, 0]}, {"images": images})

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]
        reports = replay(root)
        data = json.loads((root / "normal_parts_span_step_results.json").read_text())
        self.assertEqual(len(reports), 5)
        for pairs in reports.values():
            for record in pairs.values():
                metrics = record["metrics"]
                self.assertEqual(metrics["logical_anomalies"]["misses"], 0)
                for k in ("logical_anomalies", "combined", "structural_anomalies"):
                    self.assertTrue(metrics[k]["passed"])
        for record in data["splicing_connectors"].values():
            controls = record["controls"]
            self.assertEqual(controls["signed"]["report"]["clean"], 0)
            self.assertGreater(controls["absolute"]["report"]["clean"], 0)
            self.assertEqual(record["models"]["signed"]["probe"]["temporary"], 0)
            self.assertTrue(
                all(
                    k.startswith("logical_anomalies/")
                    for k in controls["signed"]["changes"]
                )
            )
