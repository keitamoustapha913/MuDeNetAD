import unittest

import numpy as np
import torch

from normal_parts import site_pair_identity as pairs


class TestPairIdentity(unittest.TestCase):
    def test_complementarity_without_explicit_type_labels(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 0.05, (64, 2, 8)).astype("f")
        samples[:, 0] += 1
        samples[:, 1] -= 1
        samples[::2] = samples[::2, ::-1].copy()
        state = torch.get_rng_state()
        predict = pairs.fit_identity(samples, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for group, expected in [(samples, False), (samples[:, [0, 0]], True)]:
            flags = np.abs(predict(group).sum(1) - 1) > 0.5
            self.assertTrue(np.all(flags == expected))

    def test_pair_search_finds_disjoint_support(self):
        field = np.zeros((2, 120, 180), "f")
        field[0, 25:35, 40:80] = 1
        field[1, 85:95, 55:115] = 1
        pair = pairs.pair_search(field, [40, 60], 10)
        self.assertEqual(sorted(pair[:, 4]), [40, 60])
        np.testing.assert_allclose(sorted(pair[:, 2]), [30, 90], atol=2)

    def test_extent_marks_both_possible_explanations_only(self):
        image = np.zeros((100, 160), "B")
        parts = [[1, 0, 20, 20, 0, 40], [1, 0, 120, 70, 180, 40]]
        mask = pairs.endmask(image, parts, [40, 60], 10)
        self.assertEqual(mask[20, 70], 1)
        self.assertEqual(mask[70, 70], 1)
        self.assertEqual(mask[20, 40], 0)
        self.assertEqual(mask[70, 100], 0)
        np.testing.assert_array_equal(
            mask, pairs.endmask(image, parts[::-1], [40, 60], 10)
        )

    def test_swap_check_pairs_like_parts_despite_reversed_proposals(self):
        masks = np.zeros((4, 10, 30), "B")
        masks[:, 5, 5] = 1
        masks[:, 5, 25] = 2
        aligned = np.tile([[1, 0, 0, 5, 0, 10], [0, 1, 20, 5, 0, 10]], (4, 1, 1))
        aligned[::2] = aligned[::2, ::-1].copy()
        counts = pairs.swap_check(lambda x: x, aligned[:, :, 0], aligned, masks)
        self.assertEqual(counts, (4, 0, 4, 4))
