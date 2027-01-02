import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from normal_parts import shared_patch_palette as palette


class PaletteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.im = np.zeros((24, 32, 3), dtype="B")
        cls.im[:, 16:] = 255
        cls.ref = palette.Palette.learn([cls.im])

    def test_known_colors_and_quantization_endpoints(self):
        self.assertEqual(self.ref.rgb[63, 63, 63], 0)
        self.assertGreater(self.ref.rgb[32, 32, 32], 0)
        self.assertEqual(self.ref.features(self.im).shape, (24, 32, 12))
        self.assertFalse(self.ref.features(self.im).any())

    def test_relocation_changes_only_local_support(self):
        global_rgb, local, chroma = self.ref.fields(self.im[:, ::-1])
        self.assertFalse(global_rgb.any())
        self.assertFalse(chroma.any())
        self.assertTrue((local > 0).all())

    def test_color_shift_is_local_and_preserves_input(self):
        mask = np.zeros(self.im.shape[:2], "B")
        mask[4:20, 5:27] = 1
        src = self.im.copy()
        changed = palette.tint(src, mask, np.random.default_rng(42))
        np.testing.assert_array_equal(src, self.im)
        np.testing.assert_array_equal(changed[mask == 0], src[mask == 0])
        self.assertTrue(self.ref.fields(changed)[2].any())

    def test_training_pairs_share_sampling_and_are_repeatable(self):
        a, b = palette.examples(self.ref, [self.im] * 4)
        self.assertEqual(a.shape, (2048, 13))
        self.assertEqual(a[:, -1].sum(), 1024)
        np.testing.assert_array_equal(a[:, -1], b[:, -1])
        self.assertFalse(b[:, 8:12].any())
        self.assertTrue(a[:, 8:12].any())
        np.testing.assert_array_equal((a, b), palette.examples(self.ref, [self.im] * 4))

    def test_weighted_scores_require_color_evidence_and_resist_overflow(self):
        features = np.zeros((2, 3, 12), dtype="f")
        features[1, :, 1] = np.log1p(2)
        scores = np.array([[-1000, 0, 1000]] * 2, dtype="f")
        weighted = palette.weight(features, scores)
        np.testing.assert_array_equal(weighted[0], 0)
        np.testing.assert_allclose(weighted[1], [0, 2 * np.log(2), 2000], rtol=1e-5)

    def test_exclusion_uses_only_other_collections_for_network(self):
        roots = list(map(Path, "abcde"))

        def evaluate(root, ref, models):
            self.assertEqual(root, ref)
            for s in (42, 7):
                self.assertEqual(
                    models[f"excluded_{s}"], tuple(r for r in roots if r != root)
                )
                self.assertEqual(models[f"shared_{s}"], tuple(roots))
                self.assertEqual(models[f"moved_{s}"], tuple(r.name for r in roots))
            yield root

        with patch.multiple(
            palette,
            collect=lambda r: (r, r, r.name),
            fit=lambda groups, s: groups,
            evaluate=evaluate,
        ):
            self.assertEqual(list(palette.run(roots)), roots)
            with self.assertRaises(ValueError):
                list(palette.run(roots[:4] + [roots[0]]))
