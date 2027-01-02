import unittest

import numpy as np
import torch

from normal_parts.shared_tally_gate import combinations, gate, limit, ranking


class GateTests(unittest.TestCase):
    def test_limit_has_discrete_rank_and_rejects_ties(self):
        ref = torch.arange(1.0, 61.0)
        self.assertEqual(limit(ref), 58.0)
        self.assertTrue(limit(ref[:18]).isinf())
        scores = torch.cat([ref, torch.tensor([58.0, 58.1])])
        _, _, mask = gate(scores[:, None, None], scores, len(ref))
        self.assertEqual(mask.flatten().tolist(), [False, True])

    def test_held_out_examples_do_not_shift_cutoffs(self):
        g = torch.Generator().manual_seed(7)
        a, b = torch.rand(2, 70, 4, 4, generator=g)
        totals = torch.rand(70, generator=g)

        def run():
            return {
                k: gate(m, s, 40)
                for k, (m, s) in combinations(a, b, totals, 20).items()
            }

        before = run()
        a[-1] *= 1000
        b[-1] *= 1000
        totals[-1] = 1e8
        after = run()
        for key in before:
            for x, y in zip(before[key], after[key]):
                torch.testing.assert_close(x[:-1], y[:-1])

    def test_score_can_veto_unchanged_outline(self):
        x = torch.ones(50, 2, 2)
        x[-1, 0, 1] = 5
        totals = torch.ones(50)
        totals[-1] = 0.01
        d = combinations(x, x, totals, 5)
        plain = gate(*d["match"], 44)
        weighted = gate(*d["weighted"], 44)
        torch.testing.assert_close(plain[1], weighted[1])
        self.assertTrue(plain[2].any())
        self.assertFalse(weighted[2].any())

    def test_ranking_ties_and_misses(self):
        labels = np.array(
            ["good"] * 20 + ["logical_anomalies"] * 2 + ["structural_anomalies"] * 2
        )
        actual = np.ones((24, 1, 1), int)
        predicted = torch.ones((24, 1, 1), dtype=torch.bool)
        predicted[-1] = False
        score = torch.tensor([2.0, 1.0] + [0.0] * 18 + [1.0, 1.1, 2.0, 3.0])
        self.assertEqual(ranking(score, predicted, labels, actual), [1, 1])
