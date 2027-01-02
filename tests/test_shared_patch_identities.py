import unittest
from pathlib import Path

import torch

from normal_parts.shared_patch_identities import (
    Inventory,
    adapt,
    assign,
    evidence,
    features,
    logits,
    run,
)


class IdentityTests(unittest.TestCase):
    def test_inventory_survives_reordering_but_reports_substitution(self):
        x = torch.tensor([[[-2.0, 0.0], [-2.1, 0.0], [2.0, 0.0], [2.1, 0.0]]]).repeat(
            12, 1, 1
        )
        inventory = Inventory.learn(x, 42)
        self.assertEqual(inventory.expected.tolist(), [2, 2])
        self.assertEqual(inventory.agreements, len(x))
        self.assertFalse(inventory.conflicts(x.flip(1)).any())
        w, b = adapt(x, inventory)
        x[:, 0] = x[:, -1]
        self.assertTrue(inventory.conflicts(x).all())
        self.assertTrue((evidence(x @ w + b, inventory.expected) > 0).all())

    def test_confidence_follows_the_weakest_assignment(self):
        scores = torch.tensor(
            [
                [[6.0, 1.0], [2.0, 1.0]],
                [[6.0, 1.0], [1.0, 2.0]],
                [[6.0, 1.0], [2.0, 2.0]],
            ]
        )
        self.assertEqual(evidence(scores, torch.tensor([1, 1])).tolist(), [1, 0, 0])

    def test_initial_linear_scores_give_nearest_center_counts(self):
        rng = torch.Generator().manual_seed(7)
        x = torch.randn(5, 6, 9, generator=rng)
        centers = torch.randn(3, 9, generator=rng)
        scores = logits(x, centers)
        torch.testing.assert_close(
            assign(x, centers), torch.nn.functional.one_hot(scores.argmax(-1), 3).sum(1)
        )

    def test_features_follow_reranked_points(self):
        patches = torch.zeros(1, 3, 11, 11)
        patches[0, 1, 5, 5] = 1
        points = torch.tensor([[[0, 0], [1, 1], [2, 2]]])
        weight = torch.zeros(121)
        weight[60] = 1
        _, xy, x = features((torch.ones(1, 3), points, patches), None, weight, 1)
        self.assertEqual(xy[0, 0].tolist(), [1, 1])
        self.assertGreater(float(x[0, 0, 60]), 0)

    def test_distinct_collections(self):
        with self.assertRaises(ValueError):
            next(run([Path(".")] * 5))

    def test_replay_matches_count_baseline(self):
        root = Path(__file__).resolve().parents[1]
        before = (root / "shared_patch_queries_results.txt").read_text().splitlines()
        after = (root / "shared_patch_identities_results.txt").read_text().splitlines()
        self.assertEqual(len(after), 50)
        for prior, new in zip(before, after, strict=True):
            old, row = prior.split(), new.split()
            self.assertEqual(row[:6], old[:6])
            if old[-1] == "inactive":
                self.assertEqual(old, row)
            elif row[-1] != "unstable":
                self.assertEqual(row[12:18], old[-6:])
                self.assertEqual(len(row), 12 + 7 * 7)
