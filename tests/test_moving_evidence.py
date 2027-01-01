import unittest

import numpy as np
import torch

from moving_evidence import decisions, fit, mix, strengths
from moving_evidence_audit import measurement, trials


class EvidenceTests(unittest.TestCase):
    def test_partial_targets_match_actual_blends(self):
        positive = torch.ones((3, 3, 24, 24))
        x, y = mix(positive, -positive, torch.randn(3, 1, 4, 4))
        torch.testing.assert_close(x, (2 * y - 1).expand_as(x))
        self.assertEqual(y.shape, (3, 1, 24, 24))

    def test_model_keeps_each_proposal_separate(self):
        samples = torch.randn(4, 5, 3, 24, 24)
        state = torch.get_rng_state()
        model = fit(samples, 2, 7, True, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(
            strengths(model, samples.flip(1)),
            strengths(model, samples)[:, ::-1],
            atol=1e-6,
        )

    def test_order_and_strict_validation_limits(self):
        valid = np.array([[0.9, 0.8, 0.2], [0.4, 0.95, 0.7]])
        test = np.array([[0.8, 0.4, 0.7], [0.5, 0.4, 0.9], [0.9, 0.8, 0.5]])
        limits, missing, extra = decisions(valid, test, 2)
        self.assertEqual(limits, [0.7, 0.4])
        self.assertEqual(missing.tolist(), [False, True, False])
        self.assertEqual(extra.tolist(), [False, False, True])

    def test_rejects_missing_product_and_unknown_photo(self):
        with self.assertRaises(ValueError):
            list(trials([], [], {"p": {}}))
        with self.assertRaises(ValueError):
            measurement({}, 100, {"unknown"})


class ExchangeTests(unittest.TestCase):
    def test_inventory_ignores_order_and_rotation(self):
        from moving_exchange import describe, learn

        tiles = torch.randn(6, 4, 3, 24, 24)
        bank = describe(tiles)
        model = learn(bank, 42, steps=2)
        torch.testing.assert_close(
            model(bank), model(describe(tiles.flip(1).rot90(1, (-2, -1))))
        )

    def test_one_replacement_from_another_image(self):
        from moving_exchange import replace_one

        bank = torch.arange(8)[:, None, None].expand(-1, 4, 1)
        result = replace_one(bank, torch.Generator().manual_seed(7))
        self.assertTrue(((result != bank).sum(1) == 1).all())
