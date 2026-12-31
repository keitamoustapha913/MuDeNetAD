import unittest

import numpy as np
import torch

from fine_context import FineContext, corrupt, negative_loss, render, selected, tiles


class FineContextTests(unittest.TestCase):
    def test_partial_tiles_at_both_edges(self):
        image = np.zeros((7, 13, 3), np.uint8)
        image[-1, -1] = 255
        data = tiles(image)
        self.assertEqual(data.shape, (3, 5, 3))
        np.testing.assert_array_equal(data[-1, -1], 255)
        mask = data[..., 0] > 0
        for width in [1, 2, 4]:
            actual = render(mask, image.shape[:2], width)
            self.assertEqual(actual.shape, image.shape[:2])
            self.assertEqual(actual.sum(), 1 if width != 4 else 0)

    def test_strict_limit_and_connected_growth(self):
        x = np.array([[4, 1, -1, 2], [1, 0, -1, 2]], dtype="f")
        self.assertFalse(selected(x, 4).any())
        np.testing.assert_array_equal(selected(x, 3), [[1, 1, 0, 0], [1, 0, 0, 0]])
        np.testing.assert_array_equal(selected(x - 5, -2), x > 3)

    def test_synthetic_labels_require_actual_change(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.rand(12, 3, 24, 24)
            y, labels = corrupt(x)
            self.assertTrue(labels.any())
            self.assertTrue(
                ((x - y).abs().amax(1, keepdim=True)[labels.bool()] > 0.04).all()
            )
            self.assertTrue((y >= 0).all() and (y <= 1).all())

    def test_seed_and_inference_batch_independence(self):
        x = np.random.default_rng(42).integers(256, size=(5, 25, 26, 3), dtype=np.uint8)
        a = FineContext.fit(x, 7, steps=2)
        b = FineContext.fit(x, 7, steps=2)
        np.testing.assert_array_equal(a.fields(x), b.fields(x))
        np.testing.assert_allclose(a.fields(x)[:1], a.fields(x[:1]), atol=1e-6)
        with self.assertRaises(ValueError):
            FineContext.fit(x[:1], 7)

    def test_hard_examples_and_rng_isolation(self):
        data = (
            torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).requires_grad_()
        )
        before = torch.random.get_rng_state()
        uniform = negative_loss(data, "uniform")
        hard = negative_loss(data, "hard")
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertGreater(hard.item(), uniform.item())
        hard.backward()
        self.assertEqual(torch.count_nonzero(data.grad), 4)
        self.assertTrue((data.grad[:, :, 3] > 0).all())
