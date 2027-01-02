import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import shared_patch_material as m


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.zeros((24, 32), "B")
        self.ids[:, 16:] = 1

    def test_patch_features_retain_image_aspect(self):
        image = np.zeros((320, 640, 3), "B")
        self.assertEqual(m.describe(image).shape, (80, 160, 6))

    def test_nearest_prototype_has_no_position_input(self):
        centers = np.float32([[0, 1], [9, 9]])
        data = np.float32([[[1, 2], [9, 8]], [[9, 8], [1, 2]]])
        np.testing.assert_array_equal(m.assign(data, centers), [[0, 1], [1, 0]])

    def test_mixtures_sum_to_one_and_show_both_sides_of_boundary(self):
        fields = list(m.fractions(self.ids, 2))
        self.assertEqual(len(fields), 4)
        for field in fields:
            np.testing.assert_allclose(field.sum(-1), 1, atol=1e-6)
        self.assertEqual(fields[0][10, 15, 1], 0)
        self.assertGreater(fields[1][10, 15, 1], 0)

    def test_constant_reference_is_finite_and_changed_material_is_detected(self):
        data = np.repeat(self.ids[..., None], 6, -1).astype("f")
        ref = m.Material.learn([data] * 8, n=2)
        normal = ref.encode(data)
        self.assertEqual(len(np.unique(normal)), 2)
        self.assertFalse(ref.groups)
        x = ref.features(normal)
        np.testing.assert_allclose(x, 0, atol=1e-5)
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(ref.features(1 - normal)[10, 10, 0], 1)
        np.testing.assert_array_equal(x, ref.features(normal, True))

    def test_variant_choice_follows_the_entire_histogram(self):
        a, b = self.ids.copy(), self.ids.copy()
        a[:, :24] = 0
        b[:, :24] = 1
        groups = m.variants([a] * 12 + [b] * 12, 2)
        self.assertEqual(len(groups), 2)
        ref = m.Material(None, None, np.zeros((2, 6)), [], groups)
        self.assertIsNot(ref.select(a), ref.select(b))
        moved = np.roll(a, 5, axis=1)
        self.assertIs(ref.select(moved), ref.select(a))
        self.assertGreater(ref.features(moved, True).max(), 1)

    def test_chroma_can_separate_variants_with_equal_group_counts(self):
        a, b = self.ids.copy(), 1 - self.ids
        labels = [a] * 12 + [b] * 12
        self.assertFalse(m.variants(labels, 2))
        colors = np.repeat(np.float32([[100, 110], [120, 130]]), 12, axis=0)
        groups = m.variants(labels, 2, colors)
        self.assertEqual(len(groups), 2)
        ref = m.Material(None, None, np.zeros((2, 6)), [], groups, "chroma")
        with self.assertRaises(ValueError):
            ref.select(a)
        self.assertIs(ref.select(a, colors[0]), ref.select(b, colors[0]))
        np.testing.assert_allclose(ref.features(a, True, colors[0]), 0, atol=1e-5)
        self.assertGreater(ref.features(a, True, colors[-1]).max(), 1)

    def test_point_comparison_retains_labels_and_first_three_features(self):
        x = np.ones((32, 13))
        fixed = m.point(x)
        self.assertTrue(fixed[:, :3].all())
        self.assertFalse(fixed[:, 3:12].any())
        self.assertTrue(fixed[:, 12].all())
        self.assertTrue(x.all())

    def test_union_retains_color_warning_and_rejects_equal_peaks(self):
        keys = ["distance", "mix_7", "point_7", "excluded_7", "context_7", "shared_7"]
        fields = {k: np.zeros_like(self.ids, dtype="f") for k in keys}
        fields["shared_7"][3, 4] = 2
        fields["mix_7"][9, 8] = 2
        fields["point_7"][9, 8] = 1
        masks = dict(m.masks(fields, dict.fromkeys(keys, 1), self.ids.shape, 7))
        self.assertEqual(masks["plus_mix"].sum(), 2)
        self.assertEqual(masks["plus_point"].sum(), 1)
        self.assertEqual(masks["shared"].sum(), 1)

    def test_excluded_model_omits_target_rows(self):
        roots = list(map(Path, "abcde"))

        def evaluate(root, refs, models):
            for color, fixed, mix, other in models.values():
                self.assertEqual(mix, tuple(roots))
                self.assertEqual(other, tuple(r for r in roots if r != root))
                self.assertEqual(color, tuple(r.name for r in roots))
                self.assertEqual(fixed, tuple(range(5)))
            yield root

        with (
            patch.multiple(
                m,
                collect=lambda r: (
                    (r, SimpleNamespace(groups=(), source="counts")),
                    r.name,
                    r,
                ),
                fit=lambda groups, s: groups,
                point=roots.index,
                evaluate=evaluate,
            ),
            patch("sys.stderr"),
        ):
            self.assertEqual(list(m.run(roots)), roots)
            with self.assertRaises(ValueError):
                list(m.run(roots[:4] + [roots[0]]))
