import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from boundary_chain import Chain, expand, votes
from boundary_chain_report import edited
from boundary_support_vote import distribution, permit, trials


class Constant:
    def __init__(self, value):
        self.value = value

    def __call__(self, z):
        return torch.full((len(z), 1), self.value, dtype=torch.float32)


class ChainTest(unittest.TestCase):
    def test_vote_identity_and_order(self):
        im = np.zeros((80, 80, 3), np.uint8)
        mask = np.ones((80, 80), bool)
        mask[:5] = False
        nets = [Constant(v) for v in (10, -10, 10, -10)]
        field = votes(nets, im, mask)
        self.assertEqual(set(np.unique(field)), {0, 5})
        self.assertFalse(field[mask].any())
        np.testing.assert_array_equal(expand(nets, im, mask, 2), mask | (field == 5))
        np.testing.assert_array_equal(expand(nets, im, mask, 3), mask)
        self.assertEqual(
            distribution(np.bincount(field.ravel(), minlength=16)[1:]), [0, 240, 0, 0]
        )

    def test_recount(self):
        before = {"p": {"x": [200, 50, 100]}}
        totals = [0] * 15
        totals[0], totals[2], totals[-1] = 6, 5, 4
        hits = [0] * 15
        hits[2], hits[-1] = 2, 3
        archive = {"p": {"x": [totals, hits]}}
        self.assertEqual(edited(before, archive, 1), before)
        self.assertEqual(edited(before, archive, 2)["p"]["x"], [200, 55, 109])
        self.assertEqual(edited(before, archive, 4)["p"]["x"], [200, 53, 104])
        self.assertEqual(edited(before, archive, 1, seed=7)["p"]["x"], [200, 55, 109])
        self.assertEqual(
            edited(before, archive, 1, seed=42, cap=False)["p"]["x"], [200, 55, 115]
        )

    def test_decision_labels(self):
        rows = [[10, 20, 10, [4, 0, 0, 2], [0, 0, 0, 2]]]
        examples = list(trials(rows))
        self.assertEqual(len(examples), 4)
        self.assertAlmostEqual(examples[0][1], 24 / 36 - 20 / 30)
        self.assertAlmostEqual(examples[-1][1], 24 / 32 - 20 / 30)
        self.assertFalse(permit(None, 10, [1, 0, 0, 0], 4))

    def test_route(self):
        chain = Chain.__new__(Chain)
        chain.base = Mock()
        chain.rescue = Mock()
        chain.material = [Mock(), Mock()]
        chain.edges = []
        mask = np.eye(4, dtype=bool)
        chain.base.predict.return_value = mask
        chain.material[0].propose.return_value = {}
        self.assertIs(chain.predict(None, mask), mask)
        chain.material[1].propose.assert_not_called()
        for m in chain.material:
            m.propose.return_value = {"full": mask}
        with patch("boundary_chain.refine", return_value=mask) as refine:
            self.assertIs(chain.predict(None, mask), mask)
            refine.assert_called_once()
        chain.base.predict.return_value = ~np.ones_like(mask)
        chain.predict(None, mask)
        chain.rescue.refine.assert_called_once()

    def test_disjoint_source_photographs(self):
        from pathlib import Path

        from boundary_support_vote import split

        roots = [Path(f"product{i}") for i in range(5)]

        def examples(folder, pattern):
            return [folder / f"{j}.png" for j in range(50)]

        with patch.object(Path, "glob", examples):
            training = set(split(roots, False))
            evaluation = set(split(roots, True))
        self.assertEqual(len(training), 96)
        self.assertEqual(len(evaluation), 54)
        self.assertFalse(training & evaluation)
        self.assertEqual(
            {p.parts[0] for p in training | evaluation},
            {"product0", "product1", "product2"},
        )

    def test_synthetic_audit(self):
        from boundary_support_check import audit

        rows = [
            [10, 20, 10, [4, 0, 0, 2], [0, 0, 0, 2]],
            [10, 10, 10, [1, 0, 0, 1], [0, 0, 0, 0]],
        ]
        with patch("boundary_support_check.permit", return_value=False):
            results = audit(rows, None, 4)
        self.assertEqual(results["raw"][:3], [2, 1, 1])
        self.assertEqual(results["cap"][:3], [1, 0, 1])
        self.assertEqual(results["net"], [0, 0, 0, 0])

    def test_vote_count_bounds(self):
        im = np.zeros((4, 4, 3), np.uint8)
        mask = np.eye(4, dtype=bool)
        with self.assertRaises(ValueError):
            votes([], im, mask)
        with self.assertRaises(ValueError):
            expand([Constant(10)] * 4, im, mask, 0)

    def test_matched_controls(self):
        from boundary_support_shift import paired

        rows = list(paired(np.zeros((64, 64, 3), np.uint8), np.random.default_rng(42)))
        self.assertEqual(len(rows), 2)
        (a, m, t), (b, full, target) = rows
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(t, target)
        np.testing.assert_array_equal(full, t)
        self.assertLess(m.sum(), full.sum())
        self.assertFalse((m & ~full).any())

    def test_complete_recount(self):
        from boundary_chain_report import SEEDS, data, report

        before, rows = data()
        baseline = report(before)
        for t in [edited(before, rows, 1, seed=s) for s in SEEDS] + [
            edited(before, rows, i) for i in range(1, 5)
        ]:
            summary = report(t)
            self.assertEqual(summary["passed"], 15)
            for metric in ("mean", "pooled"):
                self.assertGreater(
                    summary["all"]["structural_anomalies"][metric],
                    baseline["all"]["structural_anomalies"][metric],
                )
        result = report(edited(before, rows, 1))["all"]
        self.assertEqual(result["combined"]["healthy_alarms"], 0)
        self.assertEqual(result["combined"]["overlap"], 979)
        self.assertAlmostEqual(
            result["structural_anomalies"]["pooled"], 88.89691, places=5
        )
