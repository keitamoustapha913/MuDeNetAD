import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from context_mixture import InventoryCheck, Mixture, centered
from context_mixture_report import checked, compare, options


class MixtureTests(unittest.TestCase):
    def test_centered(self):
        tiles = torch.ones(2, 4, 3, 24, 24)
        tiles[:, :, :, :2] = 0
        self.assertIs(centered(tiles, 0), tiles)
        torch.testing.assert_close(centered(tiles, 2), torch.ones_like(tiles))

    def test_unanimity(self):
        review = Mixture()
        review.search = None
        first, second = Mock(), Mock()
        first.return_value = torch.tensor([0.8])
        second.return_value = torch.tensor([0.5])
        review.members = {
            (0, 42): (first, [None, None, None, 0.5]),
            (2, 7): (second, [None, None, None, 0.5]),
        }
        with patch("context_mixture.encode", return_value=torch.zeros(1, 4, 3, 24, 24)):
            self.assertFalse(review.inconsistent(None))
            second.return_value = torch.tensor([0.7])
            self.assertTrue(review.inconsistent(None))

    def test_preserve(self):
        review = InventoryCheck()
        prior = np.eye(2, dtype=bool)
        self.assertIs(review.refine(None, prior), prior)

    def test_reference(self):
        rows = list(compare(options()))
        self.assertEqual(len(rows), 104)
        for pair, seed, third, name, score, changes in rows:
            if name == "combined":
                self.assertEqual(len(changes), 4)
                self.assertTrue(
                    all(k.startswith("logical_anomalies/") for k in changes)
                )
                self.assertEqual(score[2], 0)

    def test_live(self):
        choices = checked()
        self.assertEqual(choices["direct"], options()["combined"])
        self.assertTrue(choices["same_reason"] <= choices["agreement"])
        self.assertEqual(len(list(compare(choices))), 32)

    def test_seed_replay(self):
        from context_mixture_report import live

        self.assertEqual(live(), live("alternate"))
