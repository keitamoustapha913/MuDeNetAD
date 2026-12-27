import unittest

import numpy as np

from normal_parts.site_relocate import foreground, prepare, relocate


class RelocateTest(unittest.TestCase):
    def test_move_disconnected_parts_preserves_background(self):
        im = np.ones((8, 8, 6), dtype="f")
        im[2:4, 1:3] = 25
        im[2:4, 5:7] = 100
        empty, moved = relocate(im, (4, 0))
        np.testing.assert_array_equal(empty, 1)
        np.testing.assert_array_equal(moved, np.roll(im, 4, 0))
        self.assertEqual(foreground(im).sum(), 8)

    def test_constant_grid(self):
        im = np.full((8, 8, 6), 25, dtype="f")
        for edit in relocate(im, (2, 4)):
            np.testing.assert_array_equal(edit, im)

    def test_queries_cannot_change_training(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(120, 8, 8, 6)).astype("f")
        a, x = prepare(train, train[:1])
        b, y = prepare(train, train[:5])
        np.testing.assert_allclose(x, y[:1])
        for method, (real, fake) in a.items():
            self.assertEqual(real.shape, fake.shape)
            np.testing.assert_array_equal(real, b[method][0])
            np.testing.assert_array_equal(fake, b[method][1])

    def test_ensemble_averages_before_threshold(self):
        import torch

        from normal_parts.site_relocate import ensemble, ensemble_keys
        from normal_parts.site_scene import global_changes

        nets = {}
        for i, k in enumerate(ensemble_keys()):
            layer = torch.nn.Linear(1, 1, bias=False)
            layer.weight.data.fill_(i - 2)
            nets[k] = layer
        with torch.no_grad():
            scores = (
                ensemble(nets)(torch.tensor([[1.0], [2.0], [3.0], [-1.0]]))
                .flatten()
                .numpy()
            )
        np.testing.assert_array_equal(scores, [0.5, 1.0, 1.5, -0.5])
        np.testing.assert_array_equal(global_changes(scores, 2), [True, False])
