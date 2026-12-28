import unittest

import numpy as np
import torch

from normal_parts.site_recess import (
    Recess,
    displacement_check,
    outline,
    profile,
    reconstruction_check,
    reliability,
    scores,
)


class RecessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = np.full((64, 96, 3), 20, "B")
        cls.good[8:-8, 8:-8] = 200
        cls.missing = np.zeros(cls.good.shape[:2], bool)
        cls.missing[8:17, 38:57] = True
        cls.bad = cls.good.copy()
        cls.bad[cls.missing] = 20
        state = torch.get_rng_state()
        cls.model = Recess.learn([cls.good] * 6, [cls.good], 42)
        cls.preserved = torch.equal(state, torch.get_rng_state())

    def test_masked_training_and_reconstruction(self):
        self.assertTrue(self.preserved)
        result = reconstruction_check(self.model, [self.good])
        self.assertEqual(result.shape, (1, 2))
        self.assertLess(result.max(), 0.5)
        for mask in self.model.options(self.bad, np.zeros_like(self.missing)):
            np.testing.assert_array_equal(mask, self.missing)

    def test_reject_healthy_and_preserve_unrelated_predictions(self):
        empty = np.zeros_like(self.missing)
        for mask in self.model.options(self.good, empty):
            self.assertFalse(mask.any())
        prior = empty.copy()
        prior[32:52, 30:50] = True
        for mask in self.model.options(self.bad, prior):
            np.testing.assert_array_equal(mask, prior)

    def test_outline_from_each_direction(self):
        for i in range(4):
            good, bad = np.rot90(self.good, i), np.rot90(self.bad, i)
            expected = profile(good, 100)
            raw = profile(bad, 100)
            mask = outline(raw, expected, (raw - expected).argmax(), good.shape[:2])
            np.testing.assert_array_equal(mask, np.rot90(self.missing, i))

    def test_neighborhood_does_not_wrap_between_sides(self):
        a = np.zeros((1, 320), "f")
        a[0, 95] = 10
        result = scores(a, np.ones(320, bool), (64, 96))
        self.assertGreater(result[0, 95], 0)
        self.assertEqual(result[0, 96], 0)

    def test_refine_overlapping_alarm(self):
        prior = np.zeros_like(self.missing)
        prior[7:19, 36:60] = True
        for mask in self.model.options(self.bad, prior):
            np.testing.assert_array_equal(mask, self.missing)

    def test_confidence_falls_continuously_with_error(self):
        error = np.array([[0, 0.9, 1.1, 4, 0], [0, -0.9, -1.1, 4, 0]])
        weights = reliability(error, np.array([True, True, True, True, False]))
        self.assertEqual(weights[0], 1)
        self.assertEqual(weights[-1], 0)
        self.assertTrue((np.diff(weights) < 0).all())

    def test_weighted_output_independent_of_old_eligibility(self):
        from dataclasses import replace

        m = replace(self.model, valid=np.zeros_like(self.model.valid))
        median, hard, weighted, _ = m.options(self.bad, np.zeros_like(self.missing))
        self.assertFalse(median.any() or hard.any())
        np.testing.assert_array_equal(weighted, self.missing)

    def test_reproducible_displacement_counts(self):
        images = [self.good] * 4
        counts = displacement_check(self.model, images)
        np.testing.assert_array_equal(counts, displacement_check(self.model, images))
        np.testing.assert_array_equal(counts[:, 2], [16, 16])
        self.assertTrue((counts[:, 0] > 0).all())
        self.assertTrue((counts[:, 0] + counts[:, 1] <= counts[:, 2]).all())

    def test_select_validation_winner_and_skip_when_no_stretches(self):
        from unittest.mock import patch

        from normal_parts.site_recess import image_check

        for report, expected in [
            (np.array([[10, 80]]), True),
            (np.array([[80, 10]]), False),
            (np.empty((0, 2)), False),
        ]:
            with patch("normal_parts.site_recess.image_check", return_value=report):
                model = Recess.learn([self.good] * 3, [self.good], 7)
            self.assertEqual(model.use_weights, expected)
        before = self.good.copy()
        result = image_check(self.model, [self.good] * 3)
        self.assertEqual(result.shape, (3, 2))
        np.testing.assert_array_equal(self.good, before)
