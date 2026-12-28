import unittest

import numpy as np
import torch

from normal_parts.site_agreement import Agreement
from normal_parts.site_attention import Profile, differences
from normal_parts.site_grouped import edges, fit, swaps, weights


class GroupedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.bank = rng.normal(size=(32, 8, 7, 3)).astype("f")
        self.val = rng.normal(size=(12, 8, 7, 3)).astype("f")
        self.model = Agreement(self.bank)
        self.p = Profile.learn(self.model)

    def test_swaps_keep_reference_pair_and_replace_target(self):
        v = (self.val - self.model.center) / self.model.scale
        d = differences(v, self.model.bank, 14, 500) / self.p.scale
        donor = (
            differences(np.roll(v, 6, axis=0), self.model.bank, 14, 500) / self.p.scale
        )
        for ellipse in (True, False):
            ids, changed, target = swaps(self.model, self.val, self.p, 14, 500, ellipse)
            ix = np.arange(500), ids.numpy()
            np.testing.assert_array_equal(target.numpy(), d[ix])
            np.testing.assert_array_equal(changed.numpy()[ix], donor[ix])
            self.assertTrue(((changed.numpy() == d) | (changed.numpy() == donor)).all())
            self.assertGreater((changed.numpy() == d).sum(), 500)
        with self.assertRaises(ValueError):
            swaps(self.model, self.val[:1], self.p, 15)

    def test_distances_have_no_row_wraparound(self):
        dist = edges(self.p)[:, :, -1]
        self.assertGreater(dist[6, 7], dist[6, 5])
        torch.testing.assert_close(dist, dist.T)
        self.assertFalse(dist.diag().any())

    def test_no_self_link_and_deterministic(self):
        group = (
            self.p,
            self.p.gram(self.model, self.val),
            swaps(self.model, self.val, self.p, 14, 500),
        )
        for clean in (False, True):
            w, v = [weights(self.p, fit([group], 42, 4, clean=clean)) for _ in range(2)]
            np.testing.assert_array_equal(w, v)
            np.testing.assert_array_equal(w.diagonal(), 0)
            np.testing.assert_allclose((w * self.p.scale).sum(1), 1, atol=1e-6)
