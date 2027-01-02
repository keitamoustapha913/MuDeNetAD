import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from normal_parts.shared_patch_extent import Support, examples, pools, transfer
from normal_parts.shared_patch_extent_report import run
from normal_parts.shared_patch_transfer import Reference
from normal_parts.shared_patch_variation import scale, variants


class ExtentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.normal = self.rng.uniform(size=(6, 32, 40, 6)).astype("f")
        self.reference = Reference.learn(self.normal)

    def test_change_only_inside_mask(self):
        original = np.zeros_like(self.normal[0])
        donor = original + 1
        query, mask = transfer(original, donor, self.rng)
        self.assertTrue(mask.any())
        self.assertFalse(mask.all())
        for channel in range(6):
            np.testing.assert_array_equal(query[:, :, channel], mask)
        self.assertFalse(original.any())

    def test_pooling_preserves_uniform_evidence(self):
        field = np.full((17, 23), 1.25, "f")
        result = pools(field)
        self.assertEqual(result.shape, (17, 23, 4))
        np.testing.assert_allclose(result, 1.25)

    def test_constant_reference_has_finite_features(self):
        a = self.normal * 0
        support = Support.learn(Reference.learn(a), a)
        x = support.features(a[0])
        self.assertEqual(x.shape, (32, 40, 12))
        np.testing.assert_array_equal(x, 0)

    def test_training_ratios_have_unit_upper_bound(self):
        support = Support.learn(self.reference, self.normal)
        for item in self.normal:
            f = support.features(item)
            self.assertLessEqual(np.expm1(f[:, :, 8:]).max(), 1.00001)

    def test_samples_are_balanced_and_repeatable(self):
        support = Support.learn(self.reference, self.normal)
        a = examples(support, self.normal)
        np.testing.assert_array_equal(a, examples(support, self.normal))
        self.assertEqual(a.shape, (6 * 512, 13))
        self.assertEqual(a[:, -1].sum(), len(a) // 2)

    def test_variation_compensates_for_local_scale(self):
        high = np.full((30, 30), 10, "f")
        high[:, 15:] = 1
        usual = scale([high, high * 0.5])
        maps = variants(high, usual)
        np.testing.assert_allclose(maps["relative"][:, 5], 1)
        self.assertTrue((maps["relative"][:, 25] < 1).all())

    def test_held_out_network_never_sees_target_rows(self):
        roots = list(map(Path, "abcde"))

        def fake_collect(path):
            return path, [path]

        def fake_fit(groups, seed):
            return [x[0] for x in groups]

        def fake_evaluate(root, reference, models):
            self.assertEqual(reference, root)
            for seed in [42, 7]:
                self.assertEqual(models[f"shared_{seed}"], roots)
                self.assertEqual(
                    models[f"excluded_{seed}"], [p for p in roots if p != root]
                )
            yield root

        with patch.multiple(
            "normal_parts.shared_patch_extent_report",
            collect=fake_collect,
            fit=fake_fit,
            evaluate=fake_evaluate,
        ):
            self.assertEqual(list(run(roots)), roots)
