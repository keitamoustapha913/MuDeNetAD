import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.continuation import learn, predict, train
from normal_parts.paired_extent import PairedExtent


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.expected = np.array([54, 81])
        self.views = np.random.default_rng(42).integers(
            0, 256, (2, 49, 106), dtype=np.uint8
        )
        self.offsets = np.zeros((2, 106))

    def test_only_visible_prefix_affects_prediction_and_reflection_flips_sign(self):
        net = train(self.views, self.offsets, self.expected, 42, steps=3)
        ends = np.array([34, 39])
        before = predict(net, self.views, ends, self.expected)
        for v, stop in zip(self.views, ends):
            v[:, stop - 3 :] = 0
        np.testing.assert_array_equal(
            before, predict(net, self.views, ends, self.expected)
        )
        flipped = predict(net, self.views[:, ::-1].copy(), ends, self.expected)
        np.testing.assert_allclose(before, -flipped, atol=1e-6)

    def test_reproducibility_and_rng_isolation(self):
        state = torch.get_rng_state()
        nets = [
            train(self.views, self.offsets, self.expected, 7, steps=2) for _ in range(2)
        ]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(nets[0].parameters(), nets[1].parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))

    @patch("normal_parts.continuation.collect")
    @patch("normal_parts.continuation.train")
    @patch("normal_parts.continuation.control")
    def test_require_lower_validation_error_than_both_controls(
        self, control, fit, collect
    ):
        collect.return_value = (self.views, self.offsets)
        for base, old, new in [(1, 2, 1), (2, 1, 1), (3, 2, 1)]:
            control.return_value = {
                "34": {"initial": base, "adjusted": old, "learned": new}
            }
            net, report = learn(Mock(), [], [], 7)
            self.assertEqual(report["enabled"], new < min(base, old))
            self.assertIs(net, fit.return_value if report["enabled"] else None)
        collect.return_value = None
        self.assertEqual(learn(Mock(), [], [], 7), (None, {}))

    @patch("normal_parts.continuation.predict")
    def test_replace_only_shortened_part(self, predict_offsets):
        extent = PairedExtent(
            Mock(), self.expected, 6, (53, 15, 30, 18), Mock(), Mock()
        )
        predict_offsets.return_value = np.full((1, 106), 5.0)
        y, x = np.indices((49, 106))
        grid = np.stack([np.stack([x, y + i], -1) for i in (0, 50)]).astype(float)
        self.views.fill(0)

        def project(observed):
            return extent.project(
                (100, 106),
                self.views,
                grid,
                np.array(observed),
                [(0, 34, 81), (1, 54, 81)],
                correct=True,
            )

        base = project([54, 54])
        predict_offsets.assert_not_called()
        changed = project([34, 54])
        np.testing.assert_array_equal(changed[50:], base[50:])
        np.testing.assert_array_equal(changed[:50], np.roll(base[:50], 5, 0))
        self.assertEqual(predict_offsets.call_args.args[1].shape, (1, 49, 106))

    def test_refits_improve_logical_overlap_at_both_seeds(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_relationship_benchmark_results.json").read_text()
        )
        archive = json.loads(
            (root / "normal_parts_continuation_results.json").read_text()
        )
        self.assertEqual(
            archive["options"],
            {
                **baseline["options"],
                "learn_rings": True,
                "rank_frames": True,
                "learn_continuation": True,
            },
        )
        self.assertEqual(archive["summary"], summarize(archive["runs"]))
        for seed, expected in [("42", (14, 8)), ("7", (13, 10))]:
            old = baseline["runs"]["screw_bag"][seed]
            new = archive["runs"]["screw_bag"][seed]
            self.assertTrue(new["continuation"]["enabled"])
            self.assertEqual(old["counts"].keys(), new["counts"].keys())
            self.assertEqual(
                old["results"]["structural_anomalies"],
                new["results"]["structural_anomalies"],
            )

            def dice(row):
                h, p, t = row
                return 2 * h / (p + t)

            changes = {}
            for key, row in new["counts"].items():
                before = old["counts"][key]
                if row != before:
                    self.assertTrue(key.startswith("logical_anomalies/"))
                    self.assertEqual(row[2], before[2])
                    changes[key] = dice(row) - dice(before)
            self.assertEqual(
                (
                    sum(d > 0 for d in changes.values()),
                    sum(d < 0 for d in changes.values()),
                ),
                expected,
            )
            self.assertGreater(changes["logical_anomalies/091"], 0.45)
            for group in ("logical_anomalies", "combined"):
                for metric in ("dice", "macro_anomaly_dice"):
                    self.assertGreater(
                        new["results"][group][metric], old["results"][group][metric]
                    )
