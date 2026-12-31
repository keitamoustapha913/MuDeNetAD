import unittest

import numpy as np
import torch

from peak_discriminator import training_rows
from peak_transfer import limits, source
from tile_reliability import leave_one_out


class PeakTransferTest(unittest.TestCase):
    def test_source_has_no_target_rows(self):
        bank = {k: np.full((2, 3, 1), k) for k in range(5)}
        for k in bank:
            x = source(bank, k)
            self.assertEqual(set(x.flatten()), set(bank) - {k})
        with self.assertRaises(ValueError):
            source(bank, 9)

    def test_boundary_response_matches_original_position_statistic(self):
        rng = np.random.default_rng(42)
        bank = rng.random((5, 20, 20, 3), dtype="f") * 0.01
        bank[0, 0, 0] = 1
        strengths = []
        clean = np.concatenate(
            list(training_rows(bank, rng, strengths=strengths)), axis=1
        )[0]
        net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(1452, 1))
        torch.nn.init.zeros_(net[1].weight)
        torch.nn.init.zeros_(net[1].bias)
        result = limits(clean, {42: net, 7: net}, np.concatenate(strengths))
        self.assertAlmostEqual(
            result["position"],
            max(float(x.max()) for x in leave_one_out(bank)),
            places=4,
        )
        self.assertEqual(result["both"], result["position"] / 2)
        with self.assertRaises(ValueError):
            limits(clean, {}, np.ones(2))
