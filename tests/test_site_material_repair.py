import unittest

import numpy as np
import torch

from normal_parts import site_material_repair as repair


class MaterialRepairTests(unittest.TestCase):
    def setUp(self):
        self.region = np.ones((32, 32), bool)
        self.blank = np.zeros_like(self.region)
        self.score = np.zeros((16, 16), "f")
        self.score[6:9, 6:9] = 3

    def test_localizes_with_and_without_prior(self):
        for prior in (self.region, self.blank):
            mask = repair.refine(prior, prior, self.region, self.score)
            self.assertTrue(mask[14, 14])
            self.assertFalse(mask[0, 0])

    def test_keeps_partial_or_widespread_prior(self):
        partial = self.region.copy()
        partial[:1] = False
        for prior, score in [
            (partial, self.score),
            (self.region, self.score / 2),
            (self.region, self.score + 2),
        ]:
            self.assertIs(repair.refine(prior, prior, self.region, score), prior)

    def test_preserves_other_findings(self):
        result = self.blank.copy()
        result[0, 0] = True
        support = self.region.copy()
        support[:2] = False
        mask = repair.refine(self.blank, result, support, self.score)
        self.assertTrue(mask[0, 0] and mask[14, 14])
        self.assertEqual(result.sum(), 1)

    def test_validation_and_local_corruption(self):
        data = np.random.default_rng(42).standard_normal((16, 12, 12, 6)).astype("f")
        region = np.ones((12, 12), bool)
        model = repair.MaterialRepair.learn(region, data[:10], data[10:], 7)
        for score in model.maps(data[10:]):
            self.assertLessEqual(score.max(), 1.00001)
        corrupted = data[10:11].copy()
        corrupted[:, 4:8, 4:8] += 100
        raw, net, joint = model.maps(corrupted)
        self.assertGreater(net[0, 6, 6], 1.5)
        np.testing.assert_array_equal(joint, np.maximum(raw, net))

    def test_fit_reproducible_without_changing_random_state(self):
        x = torch.ones(8, 6)
        state = torch.get_rng_state()
        a, b = [repair.fit(x, 7, steps=2)(x) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_only_replace_regional_seed(self):
        previous = {7: {"integrated": [1]}, 42: {"integrated": [2]}}
        regional = {7: {key: [3] for key in repair.METHODS[1:]}}
        out = repair.extend(previous, regional)
        self.assertEqual(out[7]["integrated"], [1])
        self.assertEqual(out[7]["joint_repair"], [3])
        self.assertEqual(out[42]["joint_repair"], [2])
