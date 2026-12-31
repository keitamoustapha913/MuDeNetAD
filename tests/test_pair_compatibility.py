import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import pair_compatibility as pc
from normal_parts.pair_compatibility_results import combine
from normal_parts.pair_exchange import exchange


class PairTests(unittest.TestCase):
    def test_permutation(self):
        net = pc.Compatibility()
        x = torch.randn(8, 2, 1, 17, 60)
        torch.testing.assert_close(net(x), net(x.flip(1)), rtol=0, atol=0)

    def test_relationship(self):
        bank = [np.full((6, 17, 60), i, "B") for i in [45, 210]]
        state = torch.get_rng_state()
        net = pc.fit(bank, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x = torch.tensor(np.stack(bank)[:, 0], dtype=torch.float32)[:, None] / 128 - 1
        scores = net(x[torch.tensor([[0, 0], [1, 1], [0, 1], [1, 0]])])
        self.assertTrue((scores[:2] > 0).all() and (scores[2:] < 0).all())

    def test_abstain(self):
        with patch.object(pc.ed, "prepare", return_value=None):
            self.assertEqual(pc.Inspector.learn(None), {})
        prior = np.eye(2, dtype=bool)
        self.assertIs(pc.Inspector().predict(None, prior), prior)

    def test_replay(self):
        data = {"a": (7, [[0, 0], [0, 0]]), "b": (7, [[0, 0], [2, 4]])}
        entry = [[4, 7], [1.0, 2.0], {"a": [0, 2, 7, 5, 8], "b": [1, 3, 7, 6, 6]}]
        record = {"42": entry, "7": entry}
        rows = combine(data, record, 7)
        self.assertEqual(rows["a"][1][-1], [5, 8])
        self.assertEqual(rows["b"][1][-1], [2, 4])
        for a in [[1, 7, 5, 8], [2, 7, 9, 10], [3, 6, 5, 8], [4, 7, 4, 3]]:
            entry[2]["a"] = [0, *a]
            with self.assertRaises(ValueError):
                combine(data, record, 7)

    def test_matched_control(self):
        patches = torch.arange(10).reshape(5, 2)
        pairs = exchange(patches)
        self.assertTrue(
            torch.equal(
                pairs[:2].flatten().sort().values, pairs[2:].flatten().sort().values
            )
        )
        self.assertTrue((pairs[:, :, 0] // 2 != pairs[:, :, 1] // 2).all())
        self.assertTrue((pairs[:2, :, 0] % 2 != pairs[:2, :, 1] % 2).all())
        self.assertTrue((pairs[2:, :, 0] % 2 == pairs[2:, :, 1] % 2).all())
        with self.assertRaises(ValueError):
            exchange(patches[:1])
