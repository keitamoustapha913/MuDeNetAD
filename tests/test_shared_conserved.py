import unittest

import torch

from normal_parts.shared_conserved import Inventory, remix


class ConservedTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(12, 576, 9, generator=torch.Generator().manual_seed(1))

    def test_remix_preserves_every_location_and_block(self):
        ids = torch.arange(12)[:, None, None].expand(-1, 576, 1)
        mixed = remix(ids, 7, 4)
        self.assertTrue(torch.equal(mixed.sort(0).values, ids))
        self.assertFalse(torch.equal(mixed, ids))
        tiles = mixed.reshape(12, 6, 4, 6, 4)
        self.assertTrue((tiles == tiles[:, :, :1, :, :1]).all())
        self.assertTrue(torch.equal(mixed, remix(ids, 7, 4)))

    def test_non_tiling_blocks_rejected(self):
        with self.assertRaises(ValueError):
            remix(self.x, 7, 5)

    def test_location_independent_totals_and_additive_explanation(self):
        model = Inventory.fit(self.x[:8], 7, steps=4)
        q = self.x[8:]
        for adjust in (True, False):
            scores, parts = model.explain(q, adjust)
            torch.testing.assert_close(scores, parts.sum(1), rtol=1e-4, atol=0.001)
            torch.testing.assert_close(
                scores, model.explain(q.flip(1), adjust)[0], rtol=1e-4, atol=0.001
            )

    def test_validation_max_is_strict(self):
        model = Inventory.fit(self.x[:8], 7, steps=4)
        self.assertFalse(model.predict(self.x[8:], self.x[8:])[1].any())

    def test_fit_deterministic_and_local_rng(self):
        before = torch.get_rng_state()
        for control in ("random", "trained", "remixed"):
            a = Inventory.fit(self.x, 42, control, steps=2)
            b = Inventory.fit(self.x, 42, control, steps=2)
            self.assertTrue(torch.equal(a.expected, b.expected))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_constant_training_set_is_finite(self):
        model = Inventory.fit(torch.zeros_like(self.x), 42, steps=2)
        self.assertTrue(torch.isfinite(model.explain(self.x, True)[0]).all())

    def test_looser_gate_retains_strict_warnings(self):
        model = Inventory.fit(self.x[:6], 7, steps=4)
        scores, strict = model.predict(self.x[6:], self.x)
        again, loose = model.predict(self.x[6:], self.x, quantile=0.95)
        torch.testing.assert_close(scores, again)
        self.assertTrue((~strict | loose).all())
        self.assertGreater(loose.sum(), strict.sum())
