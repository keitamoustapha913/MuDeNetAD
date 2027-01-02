import unittest

import torch

from normal_parts.shared_patch_tally import Tally, edits, learn, pairs


class PatchTallyTests(unittest.TestCase):
    def test_disjoint_and_reproducible(self):
        for width in (2, 4, 6):
            a, b = pairs(65, width, torch.Generator().manual_seed(7))
            self.assertFalse((a[:, :, None] == b[:, None, :]).any())
            self.assertEqual(a.shape, (65, width**2))
            torch.testing.assert_close(
                (a, b), pairs(65, width, torch.Generator().manual_seed(7))
            )

    def test_difference_between_a_swap_and_copy(self):
        reference = torch.eye(4).repeat(10, 1, 1)
        moved, duplicated = edits(
            reference, torch.zeros(10, 1, dtype=torch.long), torch.full((10, 1), 2)
        )
        model = Tally(reference)
        swapped, _ = model.scores(moved)
        copied, signals = model.scores(duplicated)
        self.assertFalse(swapped.any())
        self.assertTrue((copied > 0).all())
        self.assertTrue((signals.argmax(1) == 2).all())
        self.assertTrue(torch.equal(reference[0], torch.eye(4)))

    def test_same_material_copy_is_invisible(self):
        reference = torch.ones(5, 576, 4) / 4
        _, duplicate = edits(reference, *pairs(5, 6, torch.Generator().manual_seed(1)))
        total, signal = Tally(reference).scores(duplicate)
        self.assertFalse(total.any())
        self.assertFalse(signal.any())

    def test_batch_independence(self):
        x = torch.rand(16, 576, 4, generator=torch.Generator().manual_seed(42))
        model = Tally(x[:8])
        for batch, one in zip(model.scores(x[8:]), model.scores(x[8:9])):
            torch.testing.assert_close(batch[:1], one)

    def test_learned_assignments_sum_to_one(self):
        x = torch.randn(32, 576, 3, generator=torch.Generator().manual_seed(1))
        initial, trained = learn(x, 42)
        with torch.no_grad():
            p = trained(x)
            self.assertFalse(torch.allclose(p, initial(x)))
            torch.testing.assert_close(p.sum(2), torch.ones_like(x[:, :, 0]))
