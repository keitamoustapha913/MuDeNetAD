import unittest

import numpy as np
import torch

from normal_parts.shared_site_code import distance, distribution, patches


class SiteCodeTest(unittest.TestCase):
    def test_same_patch_wrong_place(self):
        bank = torch.tensor([[[[0.0], [8.0]]], [[[1.0], [9.0]]], [[[2.0], [10.0]]]])
        expected = bank[1]
        local = distribution(bank)
        pooled = distribution(bank.reshape(-1, 1, 1, 1))
        moved = expected.flip(1)
        self.assertTrue((distance(moved, local) > distance(expected, local)).all())
        np.testing.assert_allclose(distance(moved, pooled), distance(expected, pooled))

    def test_constant_region_is_finite(self):
        bank = torch.zeros(8, 3, 4, 12)
        ref = distribution(bank)
        self.assertFalse(distance(bank[0], ref).any())
        self.assertTrue(np.isfinite(distance(bank[0] + 1, ref)).all())

    def test_patch_grid(self):
        im = np.full((64, 80, 3), 78, "B")
        grid = patches(im)
        self.assertEqual(grid.shape, (16, 20, 45))
        np.testing.assert_allclose(grid[:, :, :9], 78)
        np.testing.assert_allclose(grid[:, :, 9:], 0, atol=0.0001)


class TipTest(unittest.TestCase):
    def test_synthetic_changes(self):
        from normal_parts.shared_site_tip import distort

        x = torch.zeros(30, 2, 27, 22)
        x[:, :, 12:15, :17] = 1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            altered, label, mask = distort(x)
        self.assertEqual(altered.shape, x.shape)
        self.assertTrue(torch.equal(altered[label == 0], x[label == 0]))
        self.assertFalse(mask[label == 0].any())
        self.assertTrue(mask[label == 1].any())
        self.assertTrue(mask[label == 2].any())
        self.assertLess(float(altered[label == 1].sum()), float(x[label == 1].sum()))

    def test_require_visible_area_and_support(self):
        from normal_parts.shared_site_tip import choose

        opts = {"2_0": (1, 200), "2_4": (3, 40)}
        self.assertIsNone(choose(0, opts))
        opts["2_4"] = (0.5, 65)
        self.assertIsNone(choose(0, opts))
        opts["2_4"] = (2, 65)
        self.assertEqual(choose(0, opts), "2_4")
        self.assertIsNone(choose(1, opts))
        opts["2_4"] = (3, 350)
        opts["2_5"] = (3, 280)
        self.assertEqual(choose(0, opts), "2_5")

    def test_strong_joint_evidence(self):
        from normal_parts.shared_site_tip import choose

        opts = {"2_0": (12, 200), "2_4": (12, 160), "1_4": (11, 160)}
        self.assertEqual(choose(600, opts), "2_4")
        self.assertIsNone(choose(1200, opts))
        opts["1_4"] = (2, 160)
        self.assertIsNone(choose(600, opts))

    def test_no_replacement(self):
        from unittest.mock import Mock

        from normal_parts.shared_site_tip import TipReview

        prior = Mock()
        mask = np.ones((20, 30), bool)
        prior.predict.return_value = mask
        model = Mock()
        model.options.return_value = []
        self.assertIs(TipReview(prior, model).predict(None), mask)

        mask[:] = False
        self.assertIs(TipReview(prior, None).predict(None), mask)
