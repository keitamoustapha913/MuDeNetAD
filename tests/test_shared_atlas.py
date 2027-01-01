import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_atlas as a
from normal_parts import shared_atlas_report as report


class TransferTests(unittest.TestCase):
    def test_unseen_bank_excluded_from_all_optimizers(self):
        banks = [torch.full((9, 4, 9), i) for i in range(5)]
        with (
            patch.object(report, "train") as fit,
            patch.object(report, "clusters") as cluster,
            patch.object(report, "Atlas") as atlas,
            patch.object(report, "measure"),
        ):
            list(report.fold(banks, None, None, 2, 42))
            for call in fit.call_args_list + cluster.call_args_list:
                self.assertEqual([int(t[0, 0, 0]) for t in call.args[0]], [0, 1, 3, 4])
            for call in atlas.call_args_list:
                self.assertIs(call.args[1], banks[2])

    def test_train_is_repeatable_and_keeps_rng(self):
        source = torch.rand((16, 12, 9))
        state = torch.get_rng_state()
        left = a.train([source], 42, steps=4)
        right = a.train([source], 42, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(left(source), right(source)))

    def test_fit_does_not_update_frozen_encoder(self):
        net = a.encoder(4)
        weights = [p.detach().clone() for p in net.parameters()]
        bank = torch.rand(8, 1024, 9)
        model = a.Atlas(net, bank, bank)
        self.assertEqual(model.predict(np.zeros((99, 47, 3), "B")).shape, (99, 47))
        for p, w in zip(net.parameters(), weights, strict=True):
            self.assertTrue(torch.equal(p, w))
            self.assertIsNone(p.grad)

    def test_mismatch_beats_match(self):
        q = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        self.assertTrue(torch.all(a.divergence(q, q) == 0))
        self.assertTrue(torch.all(a.divergence(q, q.flip(0)) > 0))
        self.assertTrue(torch.all(a.affinity(q, q) > a.affinity(q, q.flip(0))))

    def test_missing_role_is_finite(self):
        q = torch.eye(3)
        ref = torch.zeros_like(q)
        ref[:, 0] = 1
        for f in (a.divergence, a.surprise):
            self.assertTrue(torch.isfinite(f(q, ref)).all())

    def test_grid_metric_matches_full_resolution_with_ties(self):
        grid = a.index_map((17, 23), side=3)
        z = np.arange(9) % 4
        mask = np.indices(grid.shape).sum(0) % 3 == 1
        projected = z[grid]
        diff = projected[mask, None] - projected[~mask]
        expected = (diff > 0).mean() + 0.5 * (diff == 0).mean()
        self.assertAlmostEqual(
            report.ranking(z, np.bincount(grid[mask]), np.bincount(grid.ravel())),
            expected,
        )

    def test_full_frame_still_counts_for_dice(self):
        model = unittest.mock.Mock()
        model.net = lambda x: x
        model.ref = torch.ones(2, 1)
        model.masks = lambda z, mode: z > 0.5
        model.fields.return_value = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        )
        y = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])
        g = np.array(
            ["good", "logical_anomalies", "logical_anomalies", "structural_anomalies"]
        )
        out = report.measure(
            model, torch.ones(1, 2, 1), (None, y, g, np.ones(2, int))
        ).split()
        self.assertEqual(list(map(float, out[2:6])), [100.0, 80.0, 100.0, 100.0])

    def test_duplicate_roots_rejected(self):
        from pathlib import Path

        with self.assertRaises(ValueError):
            list(report.run([Path(".")] * 5, 42))

    def test_accumulated_evidence_can_beat_isolated_peak(self):
        model = object.__new__(a.Atlas)
        model.limit = 6
        model.low = 2
        model.total = 5
        z = torch.tensor([[4.0, 4.0, 4.0], [7.0, 1.0, 0.0], [8.0, 1.0, 3.0]])
        self.assertEqual(model.masks(z, "strict").sum(1).tolist(), [0, 1, 1])
        self.assertEqual(model.masks(z, "peak").sum(1).tolist(), [0, 1, 2])
        self.assertEqual(model.masks(z).sum(1).tolist(), [3, 0, 2])

    def test_tied_healthy_limit_is_not_a_warning(self):
        x = torch.rand(8, 128, 9)
        model = a.Atlas(a.encoder(6), x, x)
        self.assertFalse(model.masks(model.fields(x)).any())

    def test_cutoff_separates_disjoint_simulation(self):
        z = torch.tensor([0.0, 1.0, 1.0])
        self.assertEqual(a.cutoff(z, z + 2), 1.0)
