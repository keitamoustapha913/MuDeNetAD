import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.axis_consensus import ConsensusContext, common_intervals
from normal_parts.logical_scan_results import summarize


class ConsensusTests(unittest.TestCase):
    def test_intersection_preserves_component_and_gaps(self):
        a = [(0, 0, 9), (1, 3, 10)]
        b = [(0, 0, 2), (0, 4, 10), (1, 9, 10)]
        self.assertEqual(
            common_intervals([a, b], 10), [(0, 0, 2), (0, 4, 9), (1, 9, 10)]
        )
        self.assertEqual(common_intervals([a, [], b], 10), [])

    def test_existing_prediction_and_nonmobile_route(self):
        prior = Mock()
        mask = np.zeros((9, 9), bool)
        prior.predict.return_value = mask
        model = ConsensusContext(prior)
        self.assertIs(model.predict(None), mask)
        model.detector = Mock()
        model.consensus = Mock()
        mask[0, 0] = True
        self.assertIs(model.predict(None), mask)
        model.detector.locate.assert_not_called()
        mask[0, 0] = False
        model.detector.locate.return_value = (np.ones((3, 2)), np.zeros(3))
        new = mask.copy()
        new[1, 1] = True
        model.consensus.masks.return_value = {"short": new}
        self.assertIs(model.predict(None), new)

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]

        def load(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        ref = load("evidence_context")["screw_bag"]
        runs = load("axis_consensus")
        for seed in ("42", "7"):
            base = {k: v["full"] for k, v in ref[seed]["images"].items()}
            run = runs[seed]
            self.assertEqual(run["reports"]["prior"], summarize(base))
            for method, rows in run["changes"].items():
                for key, (t, h, p) in rows.items():
                    self.assertEqual(base[key], [t, 0, 0])
                    self.assertTrue(0 <= h <= min(t, p))
                self.assertEqual(run["reports"][method], summarize(base | rows))
            for key, counts in run["changes"]["single"].items():
                self.assertEqual(
                    load("axis_balance")[seed]["changes"]["ranked"][key], counts
                )

    def test_controlled_endpoint_stability(self):
        from unittest.mock import patch

        from normal_parts.axis_consensus import AxisConsensus

        axis = Mock(tolerance=6, expected=np.array([54, 80]), bounds=(55, 4, 25, 5))
        model = AxisConsensus(axis, 4.0, 17)
        image = np.zeros((20, 106, 3), np.uint8)
        grid = np.stack(np.indices(image.shape[:2])[::-1], axis=-1)
        intervals = [(0, 30, 75)]

        def trial(ends, score=5.0):
            obs = np.column_stack([ends, [54] * 5])
            result = ([score, 8.0], intervals, intervals, np.stack([grid, grid]), obs)
            with patch("normal_parts.axis_consensus.measure", return_value=result):
                return model.masks(image, None)

        self.assertTrue(trial([32, 33, 34, 35, 36])["short"].any())
        self.assertFalse(trial([32, 33, 34, 35, 40])["stable"].any())
        self.assertFalse(trial([32] * 5, 3.0)["supported"].any())
        self.assertFalse(trial([94] * 5)["short"].any())

    def test_inventory_priority_and_empty_mask_control(self):
        root = Path(__file__).resolve().parents[1]

        def load(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        ref = load("evidence_context")["screw_bag"]
        runs = load("axis_consensus")
        for seed in ("42", "7"):
            base = {k: v["full"] for k, v in ref[seed]["images"].items()}
            compact = {
                k: [t, *m.get("restore", [0, 0])]
                for k, (t, m) in load("set_balance")[seed]["images"].items()
            }
            pair = load("axis_balance")[seed]["changes"]["ranked"]
            count = load("axis_inventory")[seed]["changes"]["verified"]
            full = compact | pair | count
            self.assertEqual(full.keys(), base.keys())
            priority = base | {k: v for k, v in full.items() if v[2]}
            self.assertLess(summarize(priority)["structural_anomalies"]["dice"], 72.0)
            added = {k: v for k, v in full.items() if v[2] and not base[k][2]}
            self.assertEqual(added, runs[seed]["changes"]["single"])
            self.assertTrue(set(added).isdisjoint(count))
