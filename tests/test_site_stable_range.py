import unittest

import numpy as np

from normal_parts.site_stable_range import StableRange


class StableRangeTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((48, 64, 3), 130, np.uint8)
        self.blank = np.zeros(self.image.shape[:2], bool)
        self.changed = self.image.copy()
        self.changed[12:22, 14:24] = 0

    def test_change_only_outside_normal_range(self):
        model = StableRange.learn([self.image, self.changed], [self.image])
        candidate = self.changed.copy()
        candidate[28:38, 40:50] = 255
        mask = model.predict(candidate, self.blank)
        self.assertTrue(mask[32, 45])
        self.assertFalse(mask[:, :30].any())
        self.assertEqual(mask.dtype, bool)
        self.assertFalse(self.blank.any())

    def test_tolerates_small_displacements(self):
        model = StableRange.learn([self.changed], [self.changed])
        shifted = np.roll(self.changed, 2, axis=1)
        self.assertFalse(model.predict(shifted, self.blank).any())

    def test_calibration_suppresses_healthy_variation(self):
        model = StableRange.learn([self.image], [self.image, self.changed])
        self.assertFalse(model.predict(self.changed, self.blank).any())
        self.assertFalse(model.predict(self.image, self.blank).any())

    def test_prior_is_preserved(self):
        model = StableRange.learn([self.image], [self.image])
        prior = self.blank.copy()
        prior[3, 3] = True
        self.assertIs(model.predict(self.changed, prior), prior)
        self.assertEqual(prior.sum(), 1)

    def test_requires_both_splits(self):
        for train, validation in [([], [self.image]), ([self.image], [])]:
            with self.assertRaises(ValueError):
                StableRange.learn(train, validation)

    def test_learned_boundary_is_repeatable_and_keeps_rng_state(self):
        import torch

        from normal_parts.site_range_boundary import boundary

        state = torch.get_rng_state()
        models = [
            StableRange.learn([self.image, self.image], [self.image], 7, "learned")
            for _ in range(2)
        ]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        a, b = [boundary(model.net, model, self.changed) for model in models]
        np.testing.assert_array_equal(a, b)
        self.assertFalse(models[0].predict(self.image, self.blank).any())
        self.assertTrue(models[0].predict(self.changed, self.blank)[16, 18])

    def test_rejects_empty_reference_split_and_unknown_method(self):
        for mode in ("learned", "unknown"):
            with self.assertRaises(ValueError):
                StableRange.learn([self.image], [self.image], 7, mode)
