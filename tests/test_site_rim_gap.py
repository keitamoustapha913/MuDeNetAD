import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_rim_gap as rim


class RimGapTests(unittest.TestCase):
    def setUp(self):
        self.pop = SimpleNamespace(count=1, radius=5, cutoff=4)
        self.model = rim.RimGap(self.pop, None, (10, 20), 0.05, 16)
        self.prior = np.zeros((80, 80), bool)
        self.views = np.zeros((2, 80, 128), "f")
        self.peaks = np.array([[3.0, 20.0, 20.0], [2.0, 55.0, 55.0]])

    def test_learn_limits_and_decline_flat_profiles(self):
        bank = self.views[None]
        self.assertIsNone(rim.limits(bank))
        bank[:, :, 12:23] = 150
        self.assertEqual(rim.limits(bank), (12, 23))
        self.assertIsNone(rim.RimGap.learn(None, [], [], 42))

    def test_sector_wraps_and_keeps_center_open(self):
        active = np.zeros(128, bool)
        active[-6:] = True
        active[:7] = True
        mask = rim.sector(self.prior.shape, (40, 40), active, (10, 20), 10)
        self.assertTrue(mask[38, 55] and mask[42, 55])
        self.assertFalse(mask[40, 40] or mask[40, 20] or mask[40, 62])

    @patch.object(rim, "arcscore")
    def test_weak_center_promotes_backup_and_requires_local_contrast_loss(self, score):
        p = np.zeros((2, 128), "f")
        p[1, :16] = 1
        score.return_value = p
        _, chosen = self.model.review(self.prior, self.peaks, self.views)
        self.assertTrue(chosen[55, 62])
        self.views[:, 14] = 100
        raw, chosen = self.model.review(self.prior, self.peaks, self.views)
        self.assertTrue(raw.any())
        self.assertIs(chosen, self.prior)

    def test_protects_inventory_and_replaced_masks(self):
        for prior, after in [(~self.prior, self.prior), (self.prior, ~self.prior)]:
            out = self.model.options(None, prior, self.prior, after)
            self.assertTrue(all(m is prior for m in out))

    def test_training_preserves_rng_and_wraps_around(self):
        bank = self.views[None].copy()
        bank[:, :, 12:23] = 150
        state = torch.random.get_rng_state()
        net = rim.arcfit(bank, 1, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        bank[:, :, 12:23, :30] = 0
        score = rim.arcscore(net, bank)
        self.assertGreater(score[0, 0, 15], score[0, 0, 90])
        np.testing.assert_allclose(
            rim.arcscore(net, np.roll(bank, 110, axis=-1)),
            np.roll(score, 110, axis=-1),
            atol=1e-5,
        )
