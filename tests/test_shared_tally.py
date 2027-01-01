import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_tally as t
from normal_parts import shared_tally_report as report


class TallyTests(unittest.TestCase):
    def setUp(self):
        self.ref = torch.zeros(3, 1024, 2)
        self.ref[:, :512, 0] = 1
        self.ref[:, 512:, 1] = 1

    def test_whole_counts_do_not_change_under_permutation(self):
        swap = self.ref.flip(1)
        self.assertTrue(torch.equal(t.pool(self.ref, 1), t.pool(swap, 1)))
        self.assertFalse(torch.equal(t.pool(self.ref, 2), t.pool(swap, 2)))
        d, _ = t.neighbors(self.ref, swap)
        self.assertTrue((d > 0).all())

    def test_same_total_different_roles(self):
        query = self.ref[:1].clone()
        query[:, :64] = torch.tensor([0.0, 1.0])
        d, idx = t.neighbors(self.ref, query)
        self.assertGreater(float(d[0]), 0)
        x = t.measurements(self.ref, query, idx)
        self.assertEqual(x.shape, (1, 17, 32, 32))
        self.assertGreater(float(x[0, 13, 0, 0]), 0)
        self.assertGreater(float(x[0, 14, 0, 0]), 0)
        self.assertLess(float(x[0, 13, 10, 0]), 0)

    def test_local_control_preserves_local_maps(self):
        a = torch.rand(3, 17, 32, 32)
        b = t.local_only(a)
        self.assertTrue(torch.equal(a[:, :3], b[:, :3]))
        self.assertTrue(torch.equal(a[:, 15:], b[:, 15:]))
        self.assertFalse(b[:, 3:15].any())

    def test_neighbors_average_whole_examples(self):
        bank = torch.cat([self.ref, self.ref.flip(1)])
        _, idx = t.neighbors(bank, self.ref)
        self.assertTrue(torch.equal(t.normprofile(bank, idx), self.ref))

    def test_edits_include_clean_examples(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x, y = t.examples(self.ref.repeat(20, 1, 1))
        self.assertTrue(torch.isfinite(x).all())
        self.assertFalse(y[::5].any())
        self.assertTrue(y[1].any())

    def test_exclude_target_from_both_training_stages(self):
        banks = list(range(5))
        with (
            patch.object(report, "train") as train,
            patch.object(t.Composition, "fit") as fit,
            patch.object(report, "measure", return_value=[]),
        ):
            list(report.fold(banks, "valid", None, 1, 7))
            self.assertEqual(train.call_args.args[0], [0, 2, 3, 4])
            for call in fit.call_args_list:
                self.assertEqual(call.args[1:4], ([0, 2, 3, 4], 1, "valid"))

    def test_auc_excludes_other_class_and_splits_ties(self):
        g = np.array([0, 0, 1, 1, 2])
        self.assertEqual(
            report.auc(np.array([1.0, 2.0, 2.0, 3.0, 5.0]), g == 1, g == 0), 0.875
        )

    def test_reject_healthy_tie(self):
        model = t.Composition(None, None, self.ref, 1, 1, False)
        z = torch.tensor([[0.4, 0.05], [0.3, 0.4]])
        d = torch.tensor([1.0, 1.1])
        self.assertEqual(model.masks(z, d).tolist(), [[False, False], [True, True]])
