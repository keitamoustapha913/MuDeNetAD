import unittest

import numpy as np
import torch

from normal_parts import site_swap_inventory as si
from normal_parts import site_swap_inventory_check as check


class InventoryTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.bank = rng.dirichlet(np.ones(6), size=(8, 8, 8)).astype("f")
        self.model = si.Inventory.learn(self.bank)

    def test_vocabulary(self):
        image = np.random.default_rng(19).integers(
            256, size=(384, 384, 3), dtype=np.uint8
        )
        x = si.samples(image)[None]
        vocab = si.Vocabulary.learn(x)
        np.testing.assert_array_equal(vocab.words, si.Vocabulary.learn(x).words)
        y = si.encode(vocab, x)
        self.assertEqual(y.shape, (1, 16, 16, 24))
        np.testing.assert_allclose(y.sum(-1), 1, atol=1e-6)

    def test_constant_counts(self):
        bank = np.full_like(self.bank, 1 / 6)
        np.testing.assert_allclose(
            si.Inventory.learn(bank).features(bank), 0, atol=1e-4
        )

    def test_word_order_is_arbitrary(self):
        reverse = self.bank[..., ::-1].copy()
        np.testing.assert_allclose(
            self.model.features(self.bank),
            si.Inventory.learn(reverse).features(reverse),
            atol=1e-4,
        )

    def test_remote_change(self):
        x = self.bank[:1].copy()
        x[:, 2:] = [1, 0, 0, 0, 0, 0]
        a = self.model.features(self.bank[:1])[0, 0, 0]
        b = self.model.features(x)[0, 0, 0]
        np.testing.assert_array_equal(a[:4], b[:4])
        self.assertGreater(abs(a[4:] - b[4:]).max(), 1)

    def test_paired_negatives_are_original_cells(self):
        ordinary = si.examples(self.model, self.bank, 1)
        paired = si.examples(self.model, self.bank, 1, paired=True)
        a, b = paired.chunk(2)
        torch.testing.assert_close(a, ordinary)
        torch.testing.assert_close(b[:, 0], ordinary[:, 0])
        mask = si.swaps(self.bank, 1)[1]
        np.testing.assert_array_equal(
            b[:, 1].numpy(), self.model.features(self.bank)[mask]
        )

    def test_matched_control(self):
        data = torch.cat([si.examples(self.model, self.bank, i) for i in (0, 1)])
        initial = data.clone()
        rng = torch.get_rng_state()
        nets = [
            (si.fit([data], 7, local=local, steps=3), local) for local in (True, False)
        ]
        torch.testing.assert_close(torch.get_rng_state(), rng)
        torch.testing.assert_close(data, initial)
        result = si.scores(self.model, self.bank, nets)
        self.assertEqual(result.shape, (3, 8, 64))
        self.assertTrue(np.isfinite(result).all())

    def test_validation_ties_and_area(self):
        val = np.ones((1, 1, 256))
        test = np.ones((1, 2, 256))
        test[:, 1] += 1
        area = np.full((2, 256), 3)
        hit = np.zeros_like(area)
        hit[1, 2] = 2
        rows = check.records(val, test, area, hit)
        np.testing.assert_array_equal(rows[0], np.zeros((2, 3)))
        np.testing.assert_array_equal(rows[1], [[768, 2, 2]] * 2)
