import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_loose_patch as loose


class LoosePatchTest(unittest.TestCase):
    def test_synthetic_occlusion_retains_background_and_seed(self):
        image = np.full((80, 80, 3), 120, "B")
        first, mask = loose.occlude(image, None, np.random.default_rng(42))
        replay, other = loose.occlude(image, None, np.random.default_rng(42))
        np.testing.assert_array_equal(mask, other)
        np.testing.assert_array_equal(first, replay)
        self.assertTrue(mask.any())
        self.assertFalse(mask.all())
        self.assertTrue((image == 120).all())
        self.assertTrue((first[mask > 0] != 120).any())

    def test_separate_color_bins_and_connected_sizes(self):
        for color, index in [
            ([0, 0, 0], 0),
            ([255, 255, 255], 64**3 - 1),
            ([4, 8, 12], 4096 + 128 + 3),
        ]:
            image = np.full((9, 9, 3), color, "B")
            self.assertTrue((loose.codes(image) == index).all())
        mask = np.zeros((20, 20), bool)
        mask[:2, :2] = mask[8:11, 8:12] = True
        sizes = loose.components(mask)
        self.assertEqual(sizes[0, 0], 4)
        self.assertEqual(sizes[9, 9], 12)
        self.assertEqual(sizes[5, 5], 0)

    def test_dark_core_needs_margin_then_includes_related_areas(self):
        gray = np.full((70, 70), 180, "B")
        region = np.ones_like(gray, bool)
        gray[5:14, 5:14] = 0
        self.assertFalse(loose.dark(gray, region, 50, 4).any())
        gray[30:44, 30:44] = 0
        gray[50, 50] = 0
        result = loose.dark(gray, region, 50, 4)
        self.assertTrue(result[6, 6])
        self.assertTrue(result[36, 36])
        self.assertFalse(result[50, 50])
        self.assertFalse(loose.dark(gray, ~region, 50, 4).any())

    def test_neural_score_counts_evidence_only_inside_region(self):
        z = np.zeros((17, 17), "f")
        z[3:7, 3:7] = 4
        z[11:15, 11:15] = 6
        region = np.zeros_like(z, bool)
        region[3, 3:6] = True
        mass = loose.evidence(z, region)
        self.assertEqual(mass[4, 4], 12)
        self.assertEqual(mass[12, 12], 0)
        z[7, 5] = 1
        self.assertTrue(loose.grow(z, mass > 10, 0)[7, 5])
        self.assertFalse(loose.grow(z, mass > 10, 2)[7, 5])
        self.assertFalse(loose.grow(z, mass > 10, 0)[12, 12])

    def test_crop_and_projection_preserve_photo_coordinates(self):
        region = np.zeros((131, 143), bool)
        region[40:61, 50:70] = True
        area = loose.bounds([region])
        local = region[area]
        material = loose.Material(local, np.zeros(64**3, int), 0, np.zeros(4))
        model = loose.Loose(area, None, [material], np.array([0, 1, 2, 1]))
        image = np.zeros((*region.shape, 3), "B")
        with patch.object(
            loose, "response", return_value=np.zeros_like(local[::2, ::2], dtype="f")
        ):
            out = model.options(image, np.zeros_like(region))
        np.testing.assert_array_equal(out["joint"], region)
        self.assertFalse(out["prior"].any())

    def test_skip_existing_alarms_and_ineligible_collections(self):
        prior = np.eye(10, dtype=bool)
        base = Mock()
        base.predict.return_value = prior
        model = loose.Loose(None, None, [], None)
        self.assertIs(loose.Inspector(base, model).predict(None), prior)
        self.assertIs(loose.Inspector(base, None).predict(None), prior)
        self.assertIsNone(loose.Loose.learn([], [], 7))
