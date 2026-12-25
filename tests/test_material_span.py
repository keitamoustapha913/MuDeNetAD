import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.material_span import Agreement, Span, describe, interval
from normal_parts.material_span_results import archives, compare
from normal_parts.span_scale import SpanScale


class TestSpan(unittest.TestCase):
    def test_alignment_rotation_and_permutation(self):
        points = np.array([[20.0, 100.0], [180.0, 100.0]])
        mask = np.zeros((201, 201), bool)
        mask[115:122, 40:150] = True
        expected = Span.locate(points, points[::-1], 50)
        turned = np.column_stack([points[:, 1], 200 - points[:, 0]])
        rotated = Span.locate(turned, turned, 50)
        sample = expected.sample(mask)
        np.testing.assert_array_equal(sample, rotated.sample(np.rot90(mask)))
        np.testing.assert_array_equal(
            rotated.project(mask.shape, sample), np.rot90(mask)
        )
        with self.assertRaises(ValueError):
            Span.locate(points, np.zeros_like(points), 50)

    def test_interval_and_measurements(self):
        x = np.zeros((81, 161), bool)
        x[20:61, :20] = True
        x[20:61, -20:] = True
        x[48:53, 20:-20] = True
        bounds = interval(x[None])
        self.assertEqual(bounds, (20, 141))
        d, w = describe(x, bounds)
        self.assertEqual(w, 5)
        np.testing.assert_array_equal(d[0], [10, 10])
        self.assertIsNone(interval(np.ones_like(x)[None]))
        self.assertIsNone(interval(np.zeros_like(x)[None]))

    def test_network_can_learn_inverted_relationship(self):
        x = np.linspace(-10, 10, 90)
        data = np.stack([np.column_stack([x, -x]), np.ones((len(x), 2))], axis=1)
        before = torch.random.get_rng_state()
        net = Agreement.fit(data, 42)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertLess(net.error(np.array([[6.0, -6.0], [1, 1]])), 1)
        self.assertGreater(net.error(np.array([[6.0, 6.0], [1, 1]])), 10)

    def test_scale_and_spare(self):
        rows = np.zeros((40, 3, 3))
        rows[:, :2, 2] = 1
        rows[:, 1, 0] = np.linspace(90, 110, 40)
        model = SpanScale.learn(rows, rows[:10], 42)
        row = rows[0].copy()
        self.assertIsNone(model.alarm(row))
        row[1, 0] = 20
        self.assertEqual(model.alarm(row), "scale")
        row[2, 2] = 1
        self.assertIsNone(model.alarm(row))
        row[:, 2] = 0
        self.assertEqual(model.alarm(row), "absent")
        row[0, 2] = 1
        self.assertIsNone(model.alarm(row))

    def test_archives(self):
        root = Path(__file__).resolve().parents[1]
        prior = archives(root)
        spans = json.loads(
            (root / "normal_parts_material_span_results.json").read_text()
        )
        scales = json.loads((root / "normal_parts_span_scale_results.json").read_text())
        self.assertEqual(set(spans), set(prior[0]))
        for name, runs in prior[0].items():
            for seed in runs:
                span = spans[name][seed]
                result = compare(*(info[name][seed] for info in prior), span)
                if name != "splicing_connectors":
                    self.assertFalse(span["images"])
                    self.assertFalse(scales[name][seed])
                    continue
                self.assertLess(span["agreement"][0], span["control"][0])
                for method in ("position_only", "width_only", "union"):
                    for key in ("dice", "mean", "overlap"):
                        self.assertGreater(result[method][key], result["prior"][key])
                    self.assertEqual(result[method]["clean"], result["prior"]["clean"])
                events = scales[name][seed]["images"]
                self.assertEqual(len(events), 14)
                for key, (area, neural, raw) in events.items():
                    self.assertEqual(neural, raw)
                    self.assertEqual(runs[seed]["images"][key][0], area)
