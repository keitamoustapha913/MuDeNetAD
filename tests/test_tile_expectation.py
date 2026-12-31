import unittest

import numpy as np
import torch

from fine_context_audit import verify
from tile_expectation import Expectation, colors, neighbors, select


class ExpectationTests(unittest.TestCase):
    def test_context_excludes_center_even_at_edges(self):
        x = torch.arange(13 * 14).reshape(1, 13, 14, 1)
        y, z = torch.meshgrid(torch.arange(13), torch.arange(14), indexing="ij")
        a = neighbors(x, 0, y.flatten(), z.flatten())
        self.assertEqual(a.shape, (13 * 14, 8, 1))
        self.assertFalse((a == x.reshape(-1, 1, 1)).any())
        with self.assertRaises(ValueError):
            neighbors(x[:, :12], 0, y, z)

    def test_fixed_reference_hidden_tile_and_laplace_mixture(self):
        x = np.random.default_rng(42).integers(256, size=(6, 17, 19, 3), dtype=np.uint8)
        before = torch.random.get_rng_state()
        net = Expectation.fit(x, 7, steps=4)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        y, z = torch.tensor([0, 8]), torch.tensor([0, 9])
        target = colors(x[:1])

        def prediction():
            return net(neighbors(target, 0, y, z), net.mean[y, z], net.scale[y, z])

        first = prediction()
        target[0, y, z] = 5
        for a, b in zip(first, prediction(), strict=True):
            self.assertTrue(torch.equal(a, b))
        logw, mu, s = first
        torch.testing.assert_close(logw.exp().sum(1), torch.ones(2))
        self.assertTrue((s >= 0.006).all())
        self.assertTrue((net.distances(mu[:, 0], mu, s)[:, 0] == 0).all())
        fields, errors = next(net.maps(x[:1]))
        self.assertEqual(set(fields), {"location", "surround", "mixture"})
        self.assertTrue(
            all(f.shape == (17, 19) and np.isfinite(f).all() for f in fields.values())
        )
        self.assertTrue(all(e >= 0 for e in errors.values()))
        with self.assertRaises(ValueError):
            next(net.maps(x[:, :16]))

    def test_growth_requires_peak(self):
        field = np.array([[8, 4, 0, 4], [4, 3, 0, 4]], "f")
        self.assertFalse(select(field, 8, 3).any())
        np.testing.assert_array_equal(select(field, 7, 3), [[1, 1, 0, 0], [1, 0, 0, 0]])

    def test_audit_rejects_reversed_limits(self):
        methods = ("location", "surround", "mixture")
        with self.assertRaisesRegex(ValueError, "diagnostics"):
            verify(
                {},
                {
                    "limits": {key: [1, 2] for key in methods},
                    "mse": dict.fromkeys(methods, 1),
                    "results": {key: {} for key in methods},
                },
            )

    def test_scoring_controls_preserve_fitted_predictions(self):
        x = np.random.default_rng(42).integers(256, size=(3, 14, 15, 3), dtype=np.uint8)
        model = Expectation.fit(x, 42, steps=2)
        for (fields, errors), (others, repeat) in zip(
            model.maps(x), model.maps(x, ablation=True), strict=True
        ):
            np.testing.assert_array_equal(fields["mixture"], others["mixture"])
            self.assertEqual(errors, repeat)
            self.assertTrue(all(np.isfinite(v).all() for v in others.values()))
