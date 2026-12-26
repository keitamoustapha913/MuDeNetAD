from unittest import TestCase

import numpy as np

from normal_parts.stable_regions import candidates
from normal_parts.tip_memory import TipMemory, descriptors, similarities


class TipTests(TestCase):
    def test_patch_retrieves_matching_tip(self):
        patches = np.random.default_rng(42).integers(
            256, size=(2, 48, 80), dtype=np.uint8
        )
        ref = descriptors(patches)[:1, :, 12:36, 20:44].reshape(1, -1)
        ref /= np.linalg.norm(ref)
        scores = similarities(ref, patches)
        self.assertAlmostEqual(float(scores[0]), 1, places=5)
        self.assertGreater(scores[0], scores[1])

    def test_original_projected_ends_reproduced(self):
        model = TipMemory(np.ones((5, 1152), "f"), 10, 7, {})
        masks = model.masks(
            np.zeros((120, 120, 3), np.uint8), np.float32([[30, 60], [90, 60]])
        )
        np.testing.assert_array_equal(masks["both"], masks["unit_pair"])
        self.assertTrue((masks["learned"] <= masks["learned_pair"]).all())

    def test_stability_uses_distinct_regions(self):
        image = np.zeros((100, 100, 3), np.uint8)
        image[20:35, 20:35] = 210
        image[60:75, 60:75] = 210
        mask = np.zeros(image.shape[:2], bool)
        mask[20:35, 20:35] = True
        stability, match, part = candidates(image, mask, [100, 150])["1"]
        self.assertEqual((stability, match), (1, 1))
        np.testing.assert_array_equal(part, mask)

    def test_learned_region_rejects_implausible_center(self):
        poses = np.array([[[x, y], [30, 60]] for x in (90, 110) for y in (50, 70)])
        model = TipMemory(np.ones((5, 1152), "f"), 10, 7, {}, poses)
        masks = model.masks(
            np.zeros((120, 120, 3), np.uint8), np.float32([[30, 60], [90, 60]])
        )
        self.assertTrue(masks["hull"][60, 97])
        self.assertFalse(masks["hull"][60, 23])
        np.testing.assert_array_equal(masks["hull"], masks["nearest"])
