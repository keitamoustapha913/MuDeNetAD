import unittest

import torch

from normal_parts.shared_group_reference import (
    Memory,
    evidence,
    features,
    simulate,
    train,
)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[0.0], [0.0]], [[2.0], [2.0]]])
        self.weights = torch.ones(2, 1)

    def test_incompatible_but_individually_familiar(self):
        scores = evidence(self.x, torch.tensor([[[0.0], [2.0]]]), self.weights)
        self.assertEqual(scores[..., 1].sum(), 0)
        self.assertTrue((scores[..., 4] == 2).all())
        self.assertTrue((scores[..., 5] == 1).all())

    def test_exclude_clean_source_for_every_comparison(self):
        for w in (self.weights, torch.eye(2)):
            scores = evidence(self.x, self.x, w, paired=True)
            self.assertTrue((scores[..., [1, 3, 4, 5]] == 4).all())
            self.assertTrue((evidence(self.x, self.x, w)[..., [1, 3, 4, 5]] == 0).all())

    def test_unpaired_rejected(self):
        with self.assertRaises(ValueError):
            evidence(self.x, self.x[:1], self.weights, paired=True)

    def test_constant_bank(self):
        x = torch.zeros_like(self.x)
        mem, (scores, labels) = Memory.learn(
            x, self.weights, x, torch.ones(2, 2, dtype=torch.bool)
        )
        self.assertTrue(torch.isfinite(scores).all())
        self.assertFalse(labels[:2].any())
        self.assertTrue(labels[2:].all())
        self.assertEqual(mem.compare(x).sum(), 0)

    def test_neighborhoods_preserve_constant_at_edges(self):
        x = torch.ones(2, 576, 2)
        self.assertTrue(
            torch.allclose(
                features(x), torch.full((2, 576, 6), torch.log(torch.tensor(2.0)))
            )
        )

    def test_reproducibility_and_edit_boundaries(self):
        x = torch.arange(1, 2305).reshape(4, 576, 1).float()
        w = torch.eye(2).repeat(288, 1)
        edited, mask = simulate(x, w, 42)
        self.assertTrue(torch.equal(edited, simulate(x, w, 42)[0]))
        self.assertTrue(torch.equal(mask, (edited != x).squeeze(-1)))
        self.assertEqual(mask[1].sum(), 288)
        data = [(edited, mask)]
        before = torch.get_rng_state()
        a = train(data, 7, steps=2)
        b = train(data, 7, steps=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(a(features(x)), b(features(x))))
