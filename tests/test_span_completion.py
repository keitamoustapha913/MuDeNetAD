import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.read_report import read_report
from normal_parts.span_completion import Completion, Partner


class TestCompletion(unittest.TestCase):
    def test_pairing_learns_opposite_role(self):
        points = np.random.default_rng(42).normal(size=(200, 2)) * 20
        pairs = np.stack([points, points * [1, -1]], axis=1)
        state = torch.random.get_rng_state()
        learned = Partner.fit(pairs, 42)
        shuffled = Partner.fit(pairs, 42, shuffle=True)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        x = np.array([[10.0, 6.0], [-12.0, 13.0]])
        target = x * [1, -1]
        np.testing.assert_allclose(learned.predict(x), target, atol=1)
        self.assertGreater(abs(shuffled.predict(x) - target).mean(), 5)

    def test_single_visible_role_required(self):
        model = Completion(None, None, None, None, None)
        for scores in ([0, 0, 0], [1, 1, 0], [1, 1, 1]):
            row = np.zeros((3, 3))
            row[:, 2] = scores
            self.assertEqual(model.masks(None, row, 0.5), {})

    def test_projection_follows_axis(self):
        constant = SimpleNamespace(mean=(10, 0), predict=lambda _: (20, 6))
        model = Completion(None, (-6, 6), constant, constant, None)
        image = np.zeros((60, 60, 3))
        row = np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0]])
        for axis in (np.array([1, 0]), np.array([0, 1])):
            normal = np.array([-axis[1], axis[0]])
            model.locate = lambda *_, a=axis, n=normal: (np.array([30, 30]), a, n, None)
            masks = model.masks(image, row, 0.5)
            np.testing.assert_allclose(
                np.argwhere(masks["partner"]).mean(0)[::-1], 30 - normal * 6
            )
            self.assertGreater(masks["partner"].sum(), masks["tip"].sum())
            self.assertNotIn("vacant", masks)
            model.background = 0
            self.assertIn("vacant", model.masks(image, row, 0.5))
            model.background = -np.inf

    def test_archive(self):
        from pathlib import Path

        from normal_parts.span_completion_results import compare, missing

        path = (
            Path(__file__).resolve().parents[1]
            / "normal_parts_linked_scan_results.json.xz"
        )
        for product, runs in read_report(path).items():
            for rows in runs.values():
                for key, row in rows.items():
                    if product != "splicing_connectors" or not key.startswith(
                        "logical_anomalies/"
                    ):
                        self.assertEqual(row["vacant"], row["profile"])
                if product != "splicing_connectors":
                    continue
                for counts in (
                    compare(rows),
                    compare(rows, exclude_full=True),
                    compare(missing(rows)),
                ):
                    for control in ("profile", "tip", "permuted"):
                        for metric in ("dice", "mean"):
                            self.assertGreater(
                                counts["vacant"][metric], counts[control][metric]
                            )
                self.assertGreater(compare(rows)["vacant"]["mean"], 80)
