import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from normal_parts import shared_patch_grain as grain


class GrainTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.image = self.rng.integers(0, 256, (120, 160), dtype="B")
        self.mask = np.zeros_like(self.image)
        self.mask[10:20, 30:60] = 1

    def test_permutation_preserves_intensities_and_disturbs_texture(self):
        changed = grain.damage(self.image, self.mask, self.rng, 0)
        np.testing.assert_array_equal(
            np.sort(changed.ravel()), np.sort(self.image.ravel())
        )
        self.assertFalse(np.array_equal(grain.bands(self.image), grain.bands(changed)))

    def test_changes_stay_inside_and_leave_source_untouched(self):
        original = self.image.copy()
        for kind in range(3):
            changed = grain.damage(self.image, self.mask, self.rng, kind)
            np.testing.assert_array_equal(
                changed[self.mask == 0], original[self.mask == 0]
            )
            self.assertTrue((changed != original).any())
            if kind == 1:
                self.assertEqual(len(np.unique(changed[self.mask > 0])), 1)
            np.testing.assert_array_equal(self.image, original)

    def test_identical_mean_does_not_hide_high_frequency_change(self):
        gray = np.full((320, 640), 100, "B")
        checker = gray.copy()
        checker[:, ::2] = 0
        checker[:, 1::2] = 200
        self.assertEqual(checker.mean(), gray.mean())
        self.assertFalse(grain.bands(gray)[..., 1:].any())
        self.assertGreater(grain.bands(checker)[..., 1].mean(), 1)

    def test_known_combinations_have_zero_lookup_distance(self):
        ref = grain.Grain.learn([grain.bands(self.image)] * 2)
        x = ref.features(self.image)
        self.assertEqual(x.shape, (120, 160, 12))
        self.assertFalse(x.any())
        for table in grain.codes(np.full((6, 7, 4), 100, "f")):
            for channel in table:
                self.assertTrue((channel == 63).all())

    def test_peak_threshold_and_union(self):
        fields = {
            key: np.zeros((6, 8), "f")
            for key in ("shared_7", "grain_7", "distance", "excluded_7", "portable_7")
        }
        fields["shared_7"][0, 0] = 2
        fields["grain_7"][4, 2] = 2
        fields["excluded_7"][4, 2] = 1
        fields["distance"][3, 4:7] = [1.1, 0.6, 0.4]
        out = grain.masks(fields, dict.fromkeys(fields, 1), (6, 8), [7])
        self.assertEqual(out["plus_grain_7"].sum(), 2)
        self.assertEqual(out["plus_excluded_7"].sum(), 1)
        self.assertEqual(out["plus_distance_7"].sum(), 3)
        self.assertEqual(out["shared_7"].sum(), 1)

    def test_paired_counts_include_healthy_predictions_in_pooled_dice(self):
        new = [(2, 2, 2), (0, 0, 2), (2, 0, 0)]
        old = [(0, 0, 2), (2, 1, 2), (0, 0, 0)]
        self.assertEqual(
            grain.summarize(new, old),
            "hits 1 gained 1 lost 1 alarms 1 mean 50.000 pooled 50.000",
        )

    def test_ablation_preserves_targets_and_nonspatial_features(self):
        x = np.ones((5, 13))
        y = grain.remove_position(x)
        self.assertFalse(y[:, 8:12].any())
        self.assertTrue(y[:, 12].all())
        self.assertTrue(y[:, :8].all())
        self.assertTrue(x.all())

    def test_exclusion_only_applies_to_the_texture_weights(self):
        roots = list(map(Path, "abcde"))

        def evaluate(root, refs, models):
            self.assertEqual(root, refs)
            for color, texture, portable, other in models.values():
                self.assertEqual(color, tuple(r.name for r in roots))
                self.assertEqual(texture, tuple(roots))
                self.assertEqual(portable, tuple("masked_" + r.name for r in roots))
                self.assertEqual(other, tuple(r for r in roots if r != root))
            yield root

        with patch.multiple(
            grain,
            remove_position=lambda r: "masked_" + r.name,
            collect=lambda r: (r, r.name, r),
            fit=lambda groups, s: groups,
            evaluate=evaluate,
        ):
            self.assertEqual(list(grain.run(roots)), roots)
            with self.assertRaises(ValueError):
                list(grain.run(roots[:4] + [roots[0]]))
