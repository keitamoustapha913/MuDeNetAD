import unittest

import numpy as np
import torch

from normal_parts import site_expected_regions as regions


class ExpectedRegionTest(unittest.TestCase):
    def test_partition_covers_every_site_including_blank_sites(self):
        images = np.zeros((8, 16, 16, 6), "f")
        images[:, :8, :, 0] = 100
        for blocks in (False, True):
            for n, ids in zip(
                (16, 64), regions.partitions(images, blocks), strict=True
            ):
                self.assertEqual(len(ids), 256)
                np.testing.assert_array_equal(np.unique(ids), np.arange(n))

    def test_vote_can_mark_an_entire_region_without_a_peak(self):
        scores = np.zeros((4, 4, 4), "f")
        scores[0, 3, 3] = 5
        scores[2, :2] = 1
        scores[3, 3, 3] = 100
        group = np.repeat([0, 1], 8)
        out = regions.region_votes(scores, 2, [group])
        np.testing.assert_array_equal(out[0], scores[2] > 0)
        np.testing.assert_array_equal(
            out[:1], regions.region_votes(scores[:-1], 2, [group])
        )
        self.assertFalse(regions.tr.outlines(scores, 2)[0, -1].any())

    def test_ceiling_includes_missing_sites_and_ignores_healthy(self):
        train = np.zeros((5, 16, 16, 6), "f")
        target = np.zeros((32, 32), bool)
        target[:8, :8] = True
        bounds = regions.ceilings(train, [None, target], target.shape)
        np.testing.assert_array_equal(bounds[0], 0)
        np.testing.assert_array_equal(bounds[1, :2], 1)
        self.assertTrue(np.all(bounds[1] > 0))

    def test_deep_controls_use_identical_initial_parameters(self):
        examples = [(torch.zeros(2, 26, 8, 8), torch.zeros(2, 8, 8))]
        local, wide = [
            regions.tr.fit(examples, 42, steps=0, dilations=d)
            for d in ((1, 1, 1, 1), (1, 2, 4, 8))
        ]
        for a, b in zip(local.parameters(), wide.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertNotEqual(local[-3].dilation, wide[-3].dilation)

    def test_calibration_matches_explicit_holdouts(self):
        x = np.random.default_rng(42).normal(size=(11, 6)).astype("f")
        x[:, 0] = 5
        observed = regions.standardize(x, 8, True)
        for i, row in enumerate(x):
            bank = np.delete(x[:8], i, 0) if i < 8 else x[:8]
            expected = (row - bank.mean(0)) / bank.std(0).clip(0.25)
            np.testing.assert_allclose(observed[i], expected, atol=1e-5)
        np.testing.assert_array_equal(
            observed[8:], regions.standardize(x, 8, False)[8:]
        )
