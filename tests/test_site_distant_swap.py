import unittest

import numpy as np
import torch

from normal_parts.site_distant_swap import (
    DistantPairs,
    SwapNet,
    examples,
    fit,
    scores,
    swaps,
)


class DistantSwapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.bank = rng.normal(size=(70, 8, 8, 3)).astype("f") * 10
        self.bank[:, 7, 7] = self.bank[:, 0, 0]
        self.model = DistantPairs.learn(self.bank)

    def test_selected_links_are_distant_and_capture_exact_copy(self):
        points = np.indices((8, 8)).reshape(2, -1).T
        delta = points[:, None] - points[self.model.partners]
        self.assertTrue((abs(delta).max(2) > 2).all())
        self.assertEqual(self.model.partners[0, 0], 63)
        self.assertGreater(self.model.corr[0, 0], 0.9)
        np.testing.assert_allclose(
            self.model.features(self.bank)[:, 0, 0, 3], 0, atol=1e-4
        )

    def test_swap_changes_only_context_for_the_donor_queries(self):
        moved, mask, donor = swaps(self.bank, 9)
        np.testing.assert_array_equal(mask.sum((1, 2)), 16)
        self.assertTrue((donor != np.arange(len(self.bank))).all())
        np.testing.assert_array_equal(moved[mask], self.bank[donor][mask])
        np.testing.assert_array_equal(moved[~mask], self.bank[~mask])
        data = examples(self.model, self.bank, 9)
        torch.testing.assert_close(
            data[:, 0, :, [0, 1, 5]], data[:, 1, :, [0, 1, 5]], rtol=0, atol=0
        )
        self.assertGreater((data[:, 0, :, 3] - data[:, 1, :, 3]).abs().sum(), 0)

    def test_constant_bank_and_invalid_inputs(self):
        grid = np.zeros_like(self.bank)
        self.assertTrue(np.isfinite(DistantPairs.learn(grid).features(grid)).all())
        with self.assertRaises(ValueError):
            DistantPairs.learn(grid, radius=8)
        with self.assertRaises(ValueError):
            swaps(grid[:1], 9)

    def test_peer_order_does_not_change_score(self):
        x = torch.from_numpy(self.model.features(self.bank[:3]))
        net = SwapNet()
        torch.testing.assert_close(net(x), net(x.flip(-2)))

    def test_training_is_repeatable_and_keeps_caller_rng(self):
        data = examples(self.model, self.bank, 12)
        state = torch.get_rng_state()
        nets = [fit([data], 7, steps=3) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        result = scores(self.model.features(self.bank[:3]), nets)
        self.assertEqual(result.shape, (4, 3, 64))
        np.testing.assert_array_equal(result[2], result[3])

    def test_spatial_comparison_preserves_paired_queries(self):
        paired = examples(self.model, self.bank, 7)
        spatial = examples(self.model, self.bank, 7, spatial=True)
        moved = examples(self.model, self.bank, 7, spatial=True, relocate=True)
        torch.testing.assert_close(spatial[:, :2], paired)
        self.assertEqual(spatial.shape, moved.shape)
        self.assertFalse(torch.equal(moved, spatial))

    def test_pooled_dice_includes_healthy_alarms_and_mean_counts_misses(self):
        from normal_parts.site_distant_swap_dice import counts, summarize

        field = np.array([[[1, 0], [0, 0]]], dtype="f")
        limits = np.array([0.5])
        mask = np.zeros((4, 4), bool)
        mask[:2, :2] = True
        correct = counts(field, limits, mask)
        missed = counts(field * 0, limits, mask)
        alarm = counts(field, limits, ~np.ones_like(mask))
        pooled, mean, hits, alarms = summarize(np.stack([correct, missed, alarm]))
        np.testing.assert_array_equal(correct, [[4, 4, 4]])
        np.testing.assert_array_equal(
            [pooled, mean, hits, alarms], [[50], [50], [1], [1]]
        )
