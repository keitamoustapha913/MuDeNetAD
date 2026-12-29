import unittest

import numpy as np
import torch

from normal_parts import site_pattern_mass as mass
from normal_parts import site_pattern_mass_check as check


class PatternMassTest(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(1).integers(
            256, size=(12, 32, 32), dtype=np.uint8
        )
        self.words = mass.vocabulary(self.images, 42, count=8)
        self.bank = mass.encode(self.words, self.images)
        self.hist = mass.blocks(self.bank, 8)

    def test_histograms_preserve_every_location(self):
        np.testing.assert_array_equal(self.hist.sum(-1), 64)
        np.testing.assert_array_equal(
            self.hist.sum(1), [np.bincount(x.ravel(), minlength=8) for x in self.bank]
        )
        np.testing.assert_array_equal(
            self.words, mass.vocabulary(self.images, 42, count=8)
        )

    def test_mobility_separates_fixed_and_alternating_patterns(self):
        pattern = np.indices((8, 8)).sum(0) % 2
        fixed = np.stack([pattern, pattern])
        moving = np.stack([pattern, 1 - pattern])
        weights = np.eye(2)
        np.testing.assert_allclose(mass.mobility(fixed, weights), 0)
        np.testing.assert_allclose(mass.mobility(moving, weights), 1)

    def test_deterministic_learning(self):
        state = torch.get_rng_state()
        for signed in (False, True):

            def fit(signed=signed):
                return mass.learn(self.words, self.hist, 42, steps=6, signed=signed)

            p = fit()
            np.testing.assert_array_equal(p, fit())
            self.assertTrue(np.isfinite(p).all())
            if not signed:
                np.testing.assert_allclose(p.sum(0), 1, atol=1e-6)
        torch.testing.assert_close(state, torch.get_rng_state())

    def test_constant_maps_do_not_trigger(self):
        hist = np.ones_like(self.hist)
        p = mass.axes(hist)
        self.assertTrue(np.isfinite(p).all())
        self.assertFalse(mass.predict(self.bank, [hist] * 3, p).any())

    def test_fallback_only_changes_blanks(self):
        base = np.array([[True, False], [False, False]])
        extra = np.array([[True, True], [False, True]])
        original = base.copy()
        unrestricted, restricted = mass.combine(base, extra, np.array([0.5, 0.9]))
        np.testing.assert_array_equal(unrestricted, np.eye(2, dtype=bool))
        np.testing.assert_array_equal(restricted, original)
        np.testing.assert_array_equal(base, original)
        rows = check.records(
            base,
            (np.array([0.9, 0.8]), [extra]),
            np.full((2, 2), 4),
            np.eye(2, dtype=int),
        )
        np.testing.assert_array_equal(rows[:, 2, :], [[4, 1, 1], [4, 1, 1]])

    def test_validation_maximum_is_strict(self):
        p = mass.axes(self.hist)
        self.assertFalse(mass.predict(self.bank, [self.hist] * 3, p).any())

    def test_whole_photo_control_and_overlap_quality(self):
        base = np.array([[True, False], [False, False], [False, False]])
        extra = np.array([[False, True], [True, False], [False, True]])
        trial = np.array([0.6, 0.7]), [extra]
        area = np.full((3, 2), 3)
        hit = np.array([[2, 0], [1, 0], [0, 2]])
        rows = check.records(base, trial, area, hit)
        np.testing.assert_array_equal(rows[:, -1, 0], [3, 6, 6])
        stats = check.details(base, trial, area, hit)
        self.assertEqual(stats["new overlap"], 2)
        self.assertEqual(stats["new Dice above 50%"], 1)
        self.assertEqual(stats["precision"], 0.5)
        self.assertEqual(stats["coverage"], 0.5)
