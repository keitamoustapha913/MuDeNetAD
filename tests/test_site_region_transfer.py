import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_region_transfer import Transfer, full


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.model = Transfer.__new__(Transfer)
        self.model.model = None
        self.model.net = (torch.nn.Linear(8, 1), torch.zeros(8), torch.ones(8))
        self.model.margin = 0.1
        mask = np.ones((32, 32), bool)
        self.model.masks = [mask]
        self.model.scatter = [1.0]
        self.model.limit = [0]
        self.model.mean = np.zeros((32, 32, 3), np.float32)
        self.model.mean[:, :, 0] = 1
        self.prior = full(mask, (64, 64))
        self.p = self.model.mean.copy()
        self.p[:, :12] = [0, 1, 0]

    def options(self):
        with patch(
            "normal_parts.site_region_transfer.probabilities", return_value=self.p
        ):
            return self.model.options(None, self.prior)

    def test_selects_largest_connected_intrusion(self):
        self.p[:8, -8:] = [0, 1, 0]
        direct, guarded, compact = self.options()[:3]
        np.testing.assert_array_equal(direct, guarded)
        np.testing.assert_array_equal(compact, guarded)
        self.assertTrue(direct[:, :24].all())
        self.assertFalse(direct[:, 24:].any())

    def test_background_loss_and_ordinary_variation(self):
        self.model.limit = [32 * 12]
        self.assertIs(self.options()[0], self.prior)
        self.model.limit = [0]
        self.p[:, :12] = [0, 0, 1]
        self.assertIs(self.options()[0], self.prior)

    def test_no_remaining_material(self):
        self.p[:, 12:] = [0, 0, 1]
        direct, guarded, compact = self.options()[:3]
        self.assertTrue(direct.sum() < self.prior.sum())
        self.assertIs(guarded, self.prior)
        self.assertIs(compact, self.prior)

    def test_widespread_change_keeps_full_warning(self):
        self.model.scatter = [0.0]
        self.p[:, 20:] = [0.6, 0.4, 0]
        direct, guarded, compact = self.options()[:3]
        self.assertIs(guarded, direct)
        self.assertIs(compact, self.prior)

    def test_preserve_partial_or_unrelated_warnings(self):
        self.prior[0, 0] = False
        with patch(
            "normal_parts.site_region_transfer.probabilities",
            side_effect=AssertionError,
        ):
            self.assertIs(self.model.options(None, self.prior)[0], self.prior)

    def test_gain_margin_preserves_uncertain_warning(self):
        for estimate, take, cautious in [
            (-0.1, False, False),
            (0.05, True, False),
            (0.2, True, True),
        ]:
            with patch("normal_parts.site_region_transfer.gain", return_value=estimate):
                direct, _, _, raw, safe = self.options()
            self.assertIs(raw, direct if take else self.prior)
            self.assertIs(safe, direct if cautious else self.prior)

    def test_synthetic_gain_training_is_repeatable(self):
        from normal_parts.site_region_transfer import gain, learn_gain, simulate

        mask = np.zeros((32, 32), bool)
        mask[:16] = True
        p = np.stack([mask, ~mask, np.zeros_like(mask)], axis=-1).astype("f")
        bank = p[None]
        rows = simulate(bank, p, [mask, ~mask], 42, 64)
        self.assertTrue(np.isfinite(rows).all())
        self.assertLess(rows[:, -1].min(), 0)
        self.assertGreater(rows[:, -1].max(), 0)
        state = torch.get_rng_state()
        scores = [gain(learn_gain(rows, 42), rows[0, :-1]) for _ in range(2)]
        self.assertEqual(*scores)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_no_simulated_candidates_leaves_learned_options_unchanged(self):
        from types import SimpleNamespace

        parts = [
            SimpleNamespace(
                mask=np.repeat(np.arange(32)[:, None] // 16 == i, 32, axis=1)
            )
            for i in range(2)
        ]
        region = SimpleNamespace(
            model=None, box=SimpleNamespace(groups={"learned": parts})
        )
        with (
            patch(
                "normal_parts.site_region_transfer.probabilities",
                return_value=self.model.mean,
            ),
            patch(
                "normal_parts.site_region_transfer.simulate", return_value=np.empty(0)
            ),
        ):
            model = Transfer(region, [None], [None], 42)
        self.assertIsNone(model.net)
        self.assertEqual(model.margin, np.inf)
        with patch(
            "normal_parts.site_region_transfer.probabilities", return_value=self.p
        ):
            prior = parts[0].mask
            options = model.options(None, prior)
            self.assertIs(options[-1], prior)
            self.assertIs(options[-2], prior)

    def test_surplus_only_replaces_empty_baseline(self):
        blank = ~self.prior
        smaller = self.prior.copy()
        smaller[:, 24:] = False
        with patch.object(self.model, "options", side_effect=lambda im, v: [v] * 5):
            for baseline, expected in [(blank, blank), (self.prior, smaller)]:
                choices = self.model.compare(None, baseline, smaller, blank)
                self.assertEqual(len(choices), len(Transfer.comparisons))
                self.assertTrue(all(v is smaller for v in choices[:-2]))
                self.assertTrue(all(v is expected for v in choices[-2:]))
