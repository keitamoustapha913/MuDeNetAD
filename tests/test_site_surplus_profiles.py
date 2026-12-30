import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_surplus_profiles as profiles


class SurplusProfileTests(unittest.TestCase):
    def test_roll_does_not_change_distance_and_calibration_uses_validation(self):
        z = np.random.default_rng(42).normal(size=(12, 3, 28, 128))
        model = profiles.Reference.fit(z[:8], z[8:])
        a = model.score(z[8:])
        self.assertAlmostEqual(model.limit, a.max())
        np.testing.assert_allclose(a, model.score(np.roll(z[8:], 13, axis=-1)))

    def test_weak_candidate_clears_and_strong_candidate_localizes(self):
        ref = profiles.Reference(None, None, None, 10)
        candidates = np.array([[0.9, 10, 10], [0.4, 20, 20]])
        with patch.object(ref, "score", return_value=np.array([1.0, 12.0])):
            clear, final = ref.predict((31, 31), candidates, None, 0.5, 4)
            self.assertFalse(clear.any())
            self.assertFalse(final.any())
            previous, final = ref.predict((31, 31), candidates, None, 0.3, 4)
            self.assertIsNone(previous)
            self.assertTrue(final[20, 20])
            self.assertFalse(final[10, 10])

    def test_ambiguous_evidence_preserves_existing_mask(self):
        ref = profiles.Reference(None, None, None, 10)
        for scores in ([10.0, 8.0], [20.0, 12.0]):
            with patch.object(ref, "score", return_value=np.array(scores)):
                self.assertEqual(
                    ref.predict((31, 31), None, None, 0.3, 4), (None, None)
                )

    def test_different_area_or_count_skips_training(self):
        evidence = ((np.zeros((5, 5)), 2, 0.5, 0), None, None)
        active = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1]], bool)
        previous = np.array([40, 40, 0])
        areas = np.array([10, 40, 0])
        self.assertIsNone(
            profiles.inspect(None, None, evidence, (active, previous), areas, object())
        )
