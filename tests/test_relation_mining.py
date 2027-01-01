import unittest

import numpy as np
import torch

from relation_mining import refine, select
from relation_shift_report import summarize
from texture_relation import train


class RelationMiningTest(unittest.TestCase):
    def test_selects_separated_high_responses(self):
        field = np.zeros((32, 32), "f")
        field[5, 7] = 1
        field[6, 7] = 0.1
        field[25, 22] = 3
        y, x = select(field, 2)
        self.assertEqual(list(zip(y, x, strict=True)), [(25, 22), (5, 7)])

    def test_training_is_repeatable_and_preserves_original(self):
        x = np.random.default_rng(42).normal(size=(4, 32, 3, 6)).astype("f")
        base = train(x, 42, steps=2)
        old = [p.clone() for p in base[2]["both"][1].parameters()]
        a, b = [refine(base, x, x[0], 42, steps=3) for _ in range(2)]
        for p, q, r, t in zip(
            old,
            base[2]["both"][1].parameters(),
            a.parameters(),
            b.parameters(),
            strict=True,
        ):
            self.assertTrue(torch.equal(p, q))
            self.assertTrue(torch.equal(r, t))
        self.assertFalse(torch.equal(old[0], next(a.parameters())))

    def test_calibration_replay_uses_strict_comparisons(self):
        def row(score):
            return [score, 0, 1, np.zeros((3, 6)).tolist()]

        run = {
            "42": {
                "train": [row(5)],
                "validation": [row(3)],
                "test": [row(3), row(5), row(7)],
            }
        }
        reference = [{"both_42": 3}, {"both_42": 2}]
        stats = summarize(run, reference)["42"]
        self.assertEqual(stats["above_both"], 1)
        self.assertEqual(stats["training_exceeds_validation"], 1)
        with self.assertRaises(ValueError):
            summarize(run, [{"both_42": 3}, {"both_42": 1}])
