import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_pair_transfer as transfer


class PairTransferTests(unittest.TestCase):
    def test_excludes_target_and_aliases(self):
        target = Path("data/boxes")
        roots = [target, Path("data/other/../boxes"), Path("a"), Path("b")]
        with patch.object(transfer, "source", side_effect=[None, "bank"]) as source:
            self.assertEqual(transfer.other_banks(target, roots, 7), ["bank"])
            self.assertEqual(
                [call.args for call in source.call_args_list],
                [(Path("a"), 7), (Path("b"), 7)],
            )

    def test_simulation_labels_partial_reciprocal_changes(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x, y = transfer.simulate(
                torch.tensor([[1.0, 0.0, 1.0, 0.0]]).repeat(256, 1)
            )
        positive = x[y[:, 0] > 0]
        self.assertTrue(len(positive) > 0 and len(positive) < len(x))
        self.assertTrue(((positive > 0) & (positive < 1)).all())
        torch.testing.assert_close(
            positive.reshape(-1, 2).sum(1), torch.ones(2 * len(positive))
        )
        self.assertFalse(y[(x[:, 1] == 1) | (x[:, 3] == 0)].any())

    def test_repeated_fit_preserves_rng(self):
        state = torch.get_rng_state()
        bank = np.ones((4, 2, 4), "f")
        a, b = [transfer.fit([bank], 42, steps=2)(torch.ones(2, 8)) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_positive_marks_only_participating_regions(self):
        parts = [(np.array([[j == i for j in range(3)]]), i) for i in range(3)]
        flags = np.array([[True, False], [False, False]])
        prior = [(False, False, 1, 2, 0), (True, False, 0, 0, 0)]
        truth = [np.array([[True, False, True]]), np.zeros((1, 3), bool)]
        result = transfer.replace(
            parts, np.array([[0, 2], [1, 2]]), flags, prior, truth
        )
        self.assertEqual(result, [(False, False, 2, 2, 2), prior[1]])

    def test_no_invented_scores_without_discovery(self):
        rows = [(False, True, 3, 4, 2)]
        result = transfer.extend(None, None, {42: {"joint_repair": rows}}, {})
        self.assertEqual(set(result[42]), set(transfer.METHODS))
        for value in result[42].values():
            self.assertIs(value, rows)

    def test_matching_codes_are_not_partners(self):
        parts = [(np.ones((2, 2), bool), 3)] * 2
        with patch.object(transfer, "decide") as decision:
            result = transfer.compare(
                type("Model", (), {"parts": parts}), [], [1], [2], [], 42
            )
            decision.assert_not_called()
            self.assertEqual(result["pair_transfer"], [2])
