import unittest

import numpy as np
import torch

from normal_parts.shared_zone import Zone, descriptors, group_sites, train_context
from normal_parts.shared_zone_report import apply


class ZoneTests(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(42).integers(
            256, size=(12, 96, 120, 3), dtype="B"
        )
        self.bank = np.stack([descriptors(im) for im in self.images])

    def test_features(self):
        self.assertEqual(self.bank.shape, (12, 16, 20, 21))
        self.assertTrue(np.isfinite(self.bank).all())
        self.assertIsNone(Zone.learn([], [], 7))

    def test_sites(self):
        a = group_sites(self.bank, 8, 7)
        self.assertEqual(len(np.unique(a)), 8)
        np.testing.assert_array_equal(a, group_sites(self.bank, 8, 7))

    def test_patch_location(self):
        labels = group_sites(self.bank, 8, 7)
        before = torch.get_rng_state()
        score = train_context(self.bank, labels, 7, steps=4)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        y = score(self.bank[:1])
        self.assertEqual(y.shape, (1, 16, 20))
        self.assertTrue((y >= 0).all())
        np.testing.assert_array_equal(
            y, train_context(self.bank, labels, 7, steps=4)(self.bank[:1])
        )

    def test_peak_component(self):
        zone = Zone()
        zone.groups = np.zeros((16, 20))
        zone.ceiling = np.ones_like(zone.groups)
        z = np.zeros((1, 16, 20), "f")
        z[0, 2:6, 2:6] = 4
        z[0, 11:, 11:] = 3
        zone.infer = lambda x: z
        zone.limits = np.array([4, 3, 5])
        opts = dict(zone.options(self.images[0]))
        self.assertEqual(len(opts), 4)
        mask = opts["local_0.5"][1]
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[-5, -5])

    def test_additional_only(self):
        base = {"p": {"a": [4, 3, 5], "b": [4, 0, 0]}}
        opts = {"p": {k: [4, {"mask": [1.1, 2, 2]}] for k in ["a", "b"]}}
        result = apply(base, opts, "mask")
        self.assertEqual(result["p"], {"a": [4, 3, 5], "b": [4, 2, 2]})
        self.assertEqual(apply(base, opts, "mask", margin=1.1), base)
        self.assertEqual(apply(base, opts, "mask", True)["p"]["a"], [4, 2, 2])

    def test_confidence(self):
        from normal_parts.shared_zone import supplement

        empty = np.zeros((5, 5), bool)
        m = ~empty
        self.assertIs(supplement(empty, {"site": (3, m)}), empty)
        self.assertIs(supplement(empty, {"site": (3.1, m)}), m)
        self.assertIs(supplement(m, {"site": (4, empty)}), m)

    def test_grid_control(self):
        from normal_parts.shared_zone import Grid

        labels = Grid.regions(self.bank, 7)
        self.assertEqual(len(np.unique(labels)), 8)
        np.testing.assert_array_equal(labels, Grid.regions(self.bank * 0, 42))

    def test_mismatch(self):
        z = Zone()
        z.groups = np.zeros((8, 8))
        with self.assertRaises(ValueError):
            dict(z.options(self.images[0]))
