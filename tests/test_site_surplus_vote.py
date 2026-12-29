import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_surplus_vote as vote


class SurplusVoteTests(unittest.TestCase):
    def test_quarter_turns_keep_candidates_separate(self):
        patches = np.zeros((2, 4, 4), "f")
        patches[0, 0, 0] = 1
        patches[1, 0, :] = 1
        scores = vote.votes(lambda x: x[:, :, 0, 0], patches, 0)
        np.testing.assert_array_equal(scores, [1, 2])

    def test_only_disputed_extra_with_stable_peers_yields(self):
        image = np.zeros((8, 8, 3), "B")
        model = SimpleNamespace(
            population=SimpleNamespace(count=2, cutoff=0), detector=torch.nn.Identity()
        )
        twin = SimpleNamespace(span=SimpleNamespace(dense=None))
        mask = np.eye(8, dtype=bool)
        rows = np.ones((1, 3, 3))
        with (
            patch.object(vote, "candidates", return_value=(rows, rows)),
            patch.object(vote.extent_dense, "observe", return_value=None),
            patch.object(
                vote.exchange, "review", return_value={"exchange_extent": mask}
            ) as exchange,
            patch.object(vote, "votes") as votes,
        ):
            for support in ([4, 3, 1], [4, 2, 1], [4, 4, 2], [4, 4, 4]):
                votes.return_value = np.array(support)
                options = vote.review(image, model, twin, None)
                self.assertIs(options["exchange_first"], mask)
                self.assertEqual("surplus_vote" in options, support == [4, 3, 1])
            exchange.return_value = {}
            self.assertFalse(vote.review(image, model, twin, None))
            rows[0, -1, 0] = 0
            exchange.reset_mock()
            self.assertFalse(vote.review(image, model, twin, None))
            exchange.assert_not_called()

    def test_no_inventory_keeps_previous_results(self):
        old = [(False, True, 5, 7, 3)]
        result = vote.extend(None, {7: {"frame_choice": old}}, {}, {})
        for key in vote.METHODS:
            self.assertEqual(result[7][key], old)
            self.assertIsNot(result[7][key], old)
