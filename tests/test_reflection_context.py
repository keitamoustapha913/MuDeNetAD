import unittest

import numpy as np
import torch

from normal_parts import reflection_context as reflection


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((40, 40, 3), 170, "B")
        self.image[:, :10] = (5, 10, 200)
        self.inside = np.ones(self.image.shape[:2], bool)
        self.crop = np.s_[:, :]
        self.bounds = (110, 90)

    def test_features_cannot_see_held_out_pixel(self):
        before = reflection.examples(self.image, self.inside, self.bounds)
        self.image[20, 20] = 230
        after = reflection.examples(self.image, self.inside, self.bounds)
        np.testing.assert_array_equal(before[0][20, 20], after[0][20, 20])
        self.assertNotEqual(before[1][20, 20], after[1][20, 20])

    def test_empty_training_support(self):
        self.inside[:] = False
        self.assertIsNone(
            reflection.learn([self.image], self.crop, self.inside, self.bounds, 42)
        )

    def test_repeatable_no_torch_rng_side_effects(self):
        state = torch.get_rng_state()

        def fit():
            return reflection.learn(
                [self.image], self.crop, self.inside, self.bounds, 7, steps=6
            )

        first = fit()
        second = fit()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        changed = self.image.copy()
        changed[20, 20] = 255
        (z, m), (raw, allowed) = first(changed, control=True)
        self.assertGreater(z[20, 20], 0)
        self.assertGreater(raw[20, 20], 0)
        np.testing.assert_array_equal(m, allowed)
        np.testing.assert_array_equal(z, second(changed)[0])
        z, m = first(np.zeros_like(changed))
        self.assertFalse(m.any())
        self.assertFalse(z.any())

    def test_isolated_glint_changes_contrast_without_raising_dark_context(self):
        features, target, _ = reflection.examples(
            self.image, self.inside, self.bounds, contrast=True
        )
        self.image[20, 20] = 230
        other, bright, _ = reflection.examples(
            self.image, self.inside, self.bounds, contrast=True
        )
        np.testing.assert_array_equal(features[20, 20], other[20, 20])
        self.assertAlmostEqual(float(target[20, 20]), 0, places=3)
        self.assertGreater(bright[20, 20], 50)
        self.assertEqual(other.shape[-1], 6)

    def test_contrast_uses_dark_neighbors_and_saturation(self):
        features, _, _ = reflection.examples(
            self.image, self.inside, self.bounds, contrast=True
        )
        self.assertLess(features[20, 11, 0], features[20, 20, 0])
        self.assertGreater(features[20, 11, 1], features[20, 20, 1])
        self.assertEqual(features[20, 15, 0], features[20, 20, 0])
        self.assertLess(features[20, 15, 4], features[20, 20, 4])

    def test_contrast_control_scores_same_material(self):
        model = reflection.learn(
            [self.image], self.crop, self.inside, self.bounds, 7, contrast=True, steps=6
        )
        self.image[20, 20] = 255
        (z, m), (raw, allowed) = model(self.image, control=True)
        self.assertTrue(np.isfinite(z).all())
        self.assertGreater(raw[20, 20], 0)
        np.testing.assert_array_equal(m, allowed)
        np.testing.assert_array_equal(z, model(self.image)[0])
