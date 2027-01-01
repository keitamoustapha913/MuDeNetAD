import unittest

import numpy as np
import torch

from boundary_window import edge, edit, fit, natural, normalize, windows
from boundary_window_check import run


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(0, 200, (64, 64, 3), dtype="B")
        self.mask = np.zeros((64, 64), bool)
        self.mask[3:28, 20:38] = True

    def test_alignment_and_illumination(self):
        y, x = np.array([0, 5, 63]), np.array([0, 21, 63])
        batch = windows(self.image, self.mask, y, x)
        np.testing.assert_array_equal(batch[:, :3, 3, 3], self.image[y, x])
        np.testing.assert_array_equal(batch[:, 3, 3, 3], self.mask[y, x])
        np.testing.assert_array_equal(batch[0, :3, 0, 0], self.image[0, 0])
        b = windows(self.image + 35, self.mask, y, x)
        torch.testing.assert_close(
            normalize(torch.from_numpy(batch)), normalize(torch.from_numpy(b))
        )

    def test_natural_preserves_photo(self):
        im, mask, target = natural(self.image, np.random.default_rng(7))
        self.assertIs(im, self.image)
        self.assertTrue(mask.any())
        self.assertTrue((mask != target).any())

    def test_corrections_never_create_or_erase_alarm(self):
        for logit in (-10.0, 10.0):

            def constant(x, logit=logit):
                return torch.full((len(x), 1), logit)

            for mask in (
                self.mask,
                np.zeros_like(self.mask),
                np.ones_like(self.mask),
                np.eye(64, dtype=bool),
            ):
                outputs = edit(constant, self.image, mask)
                self.assertFalse((outputs["trim"] & ~mask).any())
                self.assertFalse((mask & ~outputs["add"]).any())
                for output in outputs.values():
                    self.assertEqual(output.any(), mask.any())
                    self.assertFalse(((output != mask) & ~edge(mask)).any())

    def test_repeatable(self):
        y, x = np.nonzero(edge(self.mask))
        inputs = torch.from_numpy(windows(self.image, self.mask, y, x))
        labels = torch.tensor(self.mask[y, x]).float()
        before = torch.get_rng_state()
        a, b = [fit(inputs, labels, 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.testing.assert_close(a(normalize(inputs)), b(normalize(inputs)))

    def test_requires_five_roots(self):
        with self.assertRaises(ValueError):
            next(run([], 7, False))

    def test_views_must_agree(self):
        def right_neighbor(x):
            return 30 * x[:, 3, 3, 4:5]

        ordinary = edit(right_neighbor, self.image, self.mask)
        self.assertFalse(np.array_equal(ordinary["both"], self.mask))
        votes = edit(right_neighbor, self.image, self.mask, rotations=True)
        np.testing.assert_array_equal(votes["both"], self.mask)

    def test_compare_rejects_missing_product(self):
        from boundary_window_report import compare

        with self.assertRaises(ValueError):
            list(compare([], 42, False, []))
