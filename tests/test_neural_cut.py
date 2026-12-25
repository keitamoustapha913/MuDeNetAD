import unittest

import numpy as np

from normal_parts.neural_cut import cut, examples, select
from normal_parts.neural_cut_results import compare


class NeuralCutTests(unittest.TestCase):
    def test_best_split_includes_endpoints(self):
        z = np.array([[-1, -1, 2], [2, 2, 2], [-1, -1, -1], [-3, 1, -2]])
        np.testing.assert_array_equal(cut(z), [2, 0, 3, 3])

    def test_examples_exclude_transition(self):
        x = np.zeros((2, 48, 3))
        x[:, 12:24] = 20
        x[:, 24:36] = 200
        x[:, 23:25] = 100
        values, labels = examples(x, 12)
        np.testing.assert_array_equal(values[:, 0].numpy() > 0, labels.numpy())
        self.assertEqual(len(values), 16)

    def test_role_precedes_neural(self):
        self.assertEqual(select({"registered", "learned"}, "neural"), "registered")
        self.assertIsNone(select({"band"}, "agreement"))
        self.assertEqual(select({"visible", "band", "learned"}, "agreement"), "band")

    def test_replay(self):
        base = {"x": [10, 2, 4]}
        route = {"links": [1], "images": {}}
        record = {
            "fit": {"learned": [1, 2, 0.9]},
            "images": {"x": [10, {"band": [7, 9], "learned": [9, 10]}]},
        }
        rows = compare(base, record, route)
        self.assertEqual(rows["neural"]["x"], [10, 9, 10])
        self.assertEqual(rows["registered"]["x"], [10, 7, 9])
        self.assertEqual(rows["before"], base)
        with self.assertRaises(ValueError):
            compare(base, record, {"links": []})

    def test_structural_alarms_are_separate(self):
        from normal_parts.neural_cut_results import structural_alarms

        key = "structural_anomalies/001"
        record = {"images": {key: [10, {"band": [3, 5]}]}}
        prior = {key: {"truth": 10, "path": [0, 0]}}
        result = structural_alarms(record, prior)
        self.assertEqual(result["registered"], 1)
        self.assertEqual(result["neural"], 0)
        with self.assertRaises(ValueError):
            structural_alarms({"images": {}}, prior)

    def test_strips_must_agree_on_direction(self):
        from normal_parts.neural_cut import votes

        self.assertEqual(votes([0, 2, 7, 9, 10], 5, 2), 2)
        self.assertEqual(votes([0, 2, 1, 9, 10], 5, 2), 3)
        self.assertEqual(votes(None, 5, 2), 0)
        options = {"band", "learned", "visible"}
        self.assertEqual(select(options, "votes_3", 2), "visible")
        self.assertEqual(select(options, "votes_3", 3), "band")

    def test_live_confirmation_matches_saved_decisions(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from normal_parts.neural_cut import confirmed_prediction

        model = SimpleNamespace(anchor=10, tolerance=2)
        with (
            patch(
                "normal_parts.neural_cut.proposals",
                return_value={"band": "projected", "learned": "network"},
            ),
            patch(
                "normal_parts.neural_cut.transverse_cuts",
                return_value=[7, 7, 10, 10, 11],
            ),
        ):
            self.assertEqual(
                confirmed_prediction(None, model, None, None, "prior"), "projected"
            )
        with (
            patch(
                "normal_parts.neural_cut.proposals",
                return_value={"band": "projected", "learned": "network"},
            ),
            patch(
                "normal_parts.neural_cut.transverse_cuts",
                return_value=[7, 13, 10, 10, 11],
            ),
        ):
            self.assertEqual(
                confirmed_prediction(None, model, None, None, "prior"), "prior"
            )

    def test_original_proposals_reproduced(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        old = json.loads(
            (root / "normal_parts_partial_context_results.json").read_text()
        )
        new = json.loads((root / "normal_parts_neural_cut_results.json").read_text())
        for s, products in new.items():
            for product, record in products.items():
                if record is None:
                    continue
                previous = old[product][s]["images"]
                self.assertEqual(record["images"].keys(), previous.keys())
                for k, (t, maps) in record["images"].items():
                    self.assertEqual(previous[k]["truth"], t)
                    for name in ("registered", "band", "visible", "paired"):
                        self.assertEqual(maps.get(name), previous[k].get(name))
