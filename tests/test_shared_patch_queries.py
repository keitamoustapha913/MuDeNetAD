import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from normal_parts import shared_patch_queries as q


class PatchQueryTests(unittest.TestCase):
    def test_training_is_repeatable_and_quarter_turn_invariant(self):
        x = torch.rand(3, 5, 11, 11)
        a = q.train([x], 7, steps=4)
        b = q.train([x], 7, steps=4)
        torch.testing.assert_close(q.embed(x, a), q.embed(x, b), rtol=0, atol=0)
        torch.testing.assert_close(
            q.embed(x, a), q.embed(x.rot90(1, (-1, -2)) + 0.1, b)
        )
        self.assertFalse(
            torch.equal(q.embed(x, a), q.embed(x, q.train([x], 7, steps=0)))
        )

    def test_reordering_keeps_centers_and_rejects_suppressed_peaks(self):
        patches = torch.zeros(1, 3, 11, 11)
        patches[0, 1, 5, 5] = 0.5
        patches[0, 2, 5, 5] = 1
        values = torch.tensor([[0.9, 0.8, -1000]])
        points = torch.tensor([[[1, 2], [3, 4], [5, 6]]])
        weights = torch.zeros(121)
        weights[60] = 1
        v, xy = q.rank((values, points, patches), None, weights)
        self.assertEqual(xy.tolist(), [[[3, 4], [1, 2], [5, 6]]])
        self.assertEqual(v[0, -1].item(), -1000)

    def test_singular_class_covariance_and_order(self):
        x = torch.tensor([[[2.0, 2.0], [0.0, 0.0], [0.0, 0.0]]]).repeat(4, 1, 1)
        w = q.fit(x, 1)
        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue(torch.all(x[:, 0] @ w > x[:, 1] @ w))

    def test_trim_changes_only_one_shortage_limit(self):
        a = torch.tensor([[7.0, 6.0, 2.0], [9.0, 3.0, 1.0], [8.0, 7.0, 6.0]])
        ref = q.shortage_reference(a, 2, True)
        self.assertEqual(ref[:, 1].tolist(), [6, 6, 7])
        self.assertEqual(a[1, 1], 3)
        torch.testing.assert_close(ref[:, [0, 2]], a[:, [0, 2]])
        self.assertIs(q.shortage_reference(a, 2, False), a)

    def test_exclusion_omits_only_target_from_encoder(self):
        rows = []
        for i in range(5):
            batch = (
                torch.ones(2, 3),
                torch.zeros(2, 3, 2),
                torch.full((2, 3, 11, 11), float(i)),
            )
            rows.append((11, 1, batch, batch, None))
        with patch.object(q, "train", return_value=None) as train:
            self.assertEqual(len(list(q.compare(rows, [7]))), 25)
        for target, call in enumerate(train.call_args_list[2:]):
            self.assertEqual(
                [int(g[0, 0, 0, 0]) for g in call.args[0]],
                [i for i in range(5) if i != target],
            )
        self.assertEqual(train.call_count, 7)

    def test_duplicates_are_invalid(self):
        with self.assertRaises(ValueError):
            next(q.run([Path(".")] * 5))
