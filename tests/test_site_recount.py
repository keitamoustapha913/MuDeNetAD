import unittest

import numpy as np
import torch

from normal_parts.site_recount import Recount, examples, rank_gaps
from normal_parts.site_recount_check import changed


class RecountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(26)
        rows = np.zeros((120, 23, 3))
        rows[:, :, 0] = np.sort(rng.normal(10, 1, (120, 23)), axis=1)[:, ::-1]
        rows[:, :4, 0] += 10
        cls.held = rows[96:]
        state = torch.get_rng_state()
        cls.model = Recount.learn(rows[:96])
        cls.preserved = torch.equal(state, torch.get_rng_state())

    def test_insertion_and_removal_keep_sorted_order_and_width(self):
        with torch.random.fork_rng(devices=[]):
            x = torch.tensor([[9.0, 8.0, 7.0, 2.0, 1.0]]).repeat(20, 1)
            rows = examples(x, 3)
            self.assertEqual(rows.shape, (60, 4))
            self.assertTrue((rows.diff(dim=1) <= 0).all())
            self.assertEqual((rows > 5).sum(1).tolist(), [3] * 20 + [2] * 20 + [4] * 20)

    def test_isolated_failures_and_systematic_shift(self):
        self.assertTrue(self.preserved)
        self.assertEqual(self.model.k, 4)
        self.assertTrue(self.model.supports(self.held))
        for mode in ("drop", "extra"):
            modified = changed(self.held, 4, mode)
            self.assertFalse(self.model.supports(modified))
            modified[5:] = self.held[5:]
            self.assertTrue(self.model.supports(modified))

    def test_ignore_units_and_reject_ties(self):
        a = torch.tensor([[9.0, 7.0, 3.0, 1.0]])
        torch.testing.assert_close(rank_gaps(a), rank_gaps(a * 3 + 12))
        self.assertFalse(self.model.supports(np.ones_like(self.held)))

    def test_empty_population(self):
        self.assertFalse(Recount(None, 0, None).supports(self.held))
