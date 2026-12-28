import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_inventory
from normal_parts import site_material_codes as codes


class MaterialCodeTests(unittest.TestCase):
    def test_learn_distinct_regions_and_preserve_random_state(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 0.01, (12, 16, 24, 3)).astype("f")
        samples[:, :, :12, 0] += 1
        samples[:, :, 12:, 1] += 1
        state = torch.get_rng_state()
        net = codes.fit(samples, 42, codes=2, steps=80)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        field = codes.encode(net, samples).mean(0)
        self.assertEqual(len(codes.interiors(field)), 2)
        self.assertNotEqual(field[8, 5].argmax(), field[8, 18].argmax())

    def test_thin_surround_is_excluded(self):
        labels = np.zeros((60, 80), int)
        labels[5:55, 5:75] = 1
        labels[5:55, 40:75] = 2
        parts = codes.interiors(np.eye(3)[labels])
        self.assertEqual({code for _, code in parts}, {1, 2})

    def test_singular_descriptors_and_unseen_change(self):
        x = np.ones((8, 2, 4), dtype="f")
        center, precision, limit = codes.calibrate(x, x)
        self.assertTrue(np.isfinite(precision).all())
        y = x[:1].copy()
        y[0, 1, 2] += 1
        flags = codes.distance(y, center, precision)[0] > limit
        np.testing.assert_array_equal(flags, [False, True])

    def test_full_or_local_outline(self):
        mask = np.ones((2, 3), bool)
        p = np.zeros((2, 3, 2), dtype="f")
        p[:, :, 0] = 1
        p[0, 2] = [0, 1]
        whole, local = codes.outline(p, [(mask, 0)], [0.1])
        self.assertTrue(whole.all())
        self.assertEqual(local.sum(), 1)
        self.assertTrue(local[0, 2])

    def test_shared_model_uses_material_after_both_inventory_checks_decline(self):
        with (
            patch.object(site_inventory, "weights"),
            patch.object(
                site_inventory.VisibleInventory, "learn_from_mass", return_value=None
            ),
            patch.object(
                site_inventory.MobileInventory, "learn", return_value=(None, {})
            ),
            patch.object(codes.MaterialCodes, "learn") as fit,
        ):
            model = site_inventory.Inventory.learn("a", "b", 7)
            fit.assert_called_once_with("a", "b", 7)
            self.assertIs(model.model, fit.return_value)
