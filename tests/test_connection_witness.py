import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.connection_inspector import ConnectionInspector, decision
from normal_parts.connection_results import run
from normal_parts.connection_witness import Witness, fit


class ConnectionTests(unittest.TestCase):
    def setUp(self):
        self.limits = {"area": 300, "quantiles": [[v] * 3 for v in range(1, 6)]}
        self.bounds = [10, 1.1]

    def choose(self, area=150, scores=(1, 2, 2, 0), shape=(8, 1, 1)):
        return decision(area, scores, shape, self.limits, self.bounds)

    def test_require_consistent_normality(self):
        self.assertEqual(self.choose(), "clear")
        self.assertIsNone(self.choose(area=100))
        self.assertIsNone(self.choose(shape=(11, 1, 1)))
        self.assertIsNone(self.choose(scores=(4, 2, 2, 0)))
        self.assertIsNone(self.choose(scores=(1, 4, 2, 1)))
        self.assertIsNone(self.choose(scores=(1, 2, 4, 0)))
        self.assertIsNone(self.choose(scores=None))

    def test_localize_only_with_matching_evidence(self):
        self.assertEqual(self.choose(220, (1, 6, 6, 0)), "0_1.0")
        self.assertIsNone(self.choose(220, (1, 6, 4, 0)))
        self.assertEqual(self.choose(30, (2, 5, 5, 1), (8, 1.2, 1)), "1_1.0")
        self.assertIsNone(self.choose(30, (2, 5, 5, 1), (8, 1.2, 0)))
        self.assertIsNone(self.choose(30, (4, 5, 5, 1), (8, 1.2, 1)))
        self.assertIsNone(self.choose(0, (2, 5, 5, 1), (8, 1.2, 1)))

    def test_unrelated_route(self):
        self.assertIsNone(Witness.learn(None, None, None, 7))
        prior = SimpleNamespace(predict=lambda image: image, route="mobile")
        inspection = ConnectionInspector(prior, None)
        self.assertEqual(inspection.route, "mobile")
        mask = np.eye(10, dtype=bool)
        self.assertIs(inspection.predict(mask), mask)

    def test_learned_relationship_and_rng_isolation(self):
        x = torch.tensor(
            np.random.default_rng(42).standard_normal((300, 7)), dtype=torch.float32
        )
        x[:, 2:4] = x[:, :2]
        before = torch.random.get_rng_state()
        net = fit(x, 42)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        broken = x.clone()
        broken[:, 2:4] = x[:, 2:4].roll(1, 0)
        self.assertGreater(net(x).mean().item(), net(broken).mean().item())

    def test_archived_comparison(self):
        root = Path(__file__).resolve().parents[1]
        for report in run(root).values():
            before = report["before"]
            after = report["selected"]
            self.assertEqual(after["clean"], before["clean"] - 2)
            for group in ("structural_anomalies", "logical_anomalies", "combined"):
                self.assertGreater(after[group]["dice"], before[group]["dice"])
                self.assertEqual(after[group]["misses"], before[group]["misses"])
            self.assertEqual(
                report["appearance_only"]["logical_anomalies"]["misses"], 40
            )

    def test_sensitivity(self):
        from normal_parts.connection_stability_results import audit

        data = audit(Path(__file__).resolve().parents[1])
        for seed, expected in (("42", 20), ("7", 13)):
            singles = [v for k, v in data[seed].items() if k.isnumeric()]
            self.assertEqual(len(singles), 20)
            self.assertEqual(
                sum(v["structural_anomalies"]["passed"] for v in singles), expected
            )
            self.assertTrue(
                all(v["structural_anomalies"]["misses"] == 13 for v in singles)
            )

    def test_integrated_results(self):
        from normal_parts.connection_progress import progress

        data = progress(Path(__file__).resolve().parents[1])
        for seed, alarms in (("42", 17), ("7", 14)):
            self.assertEqual(data[seed]["passes"], 13)
            self.assertEqual(data[seed]["overall"]["clean"], alarms)
            self.assertTrue(
                data[seed]["splicing_connectors"]["structural_anomalies"]["passed"]
            )
            self.assertEqual(data["changes"][seed]["lost"], 0)
