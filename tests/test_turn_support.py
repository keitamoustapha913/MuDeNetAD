import unittest

import numpy as np

from normal_parts.half_turn import candidate
from normal_parts.turn_support import proposal, symmetry


class TurnTest(unittest.TestCase):
    def test_find_off_center_pair_without_wrap(self):
        z = np.zeros((13, 20), dtype="f")
        z[3:5, 1:4] = [[4, 2, 1], [0, 2, 1]]
        z[7:9, 7:10] = z[3:5, 1:4][::-1, ::-1]
        z[12, 19] = 1
        response = symmetry(z)
        expected = z**2
        expected[-1, -1] = 0
        np.testing.assert_array_equal(response, expected)
        mass, mask = proposal(response, 11)
        self.assertAlmostEqual(mass, float(expected.sum()))
        self.assertFalse(mask[-1, -1])
        self.assertTrue(mask[6, 5])

    def test_blank_and_isolated_points(self):
        z = np.zeros((11, 13), dtype="f")
        mass, mask = proposal(symmetry(z), 3)
        self.assertFalse(mask.any())
        self.assertEqual(mass, 0)
        self.assertIsNone(candidate(z, mask))

    def test_limit_applies_to_both_areas(self):
        from normal_parts.turn_support import eligible

        self.assertTrue(eligible(5, 6, 1, 6))
        self.assertFalse(eligible(5, 6, 0, 6))
        self.assertFalse(eligible(5, 7, 1, 6))
        self.assertFalse(eligible(7, 5, 1, 6))

    def test_growth_preserves_existing_pixels(self):
        from types import SimpleNamespace

        from normal_parts.turn_support import TurnInspector

        old = np.array([[True, True, False]])
        new = np.array([[False, True, True]])
        prior = SimpleNamespace(route="mobile", predict=lambda im: old)
        model = SimpleNamespace(
            limits={"9_0_31": 4}, responses=lambda im: {"9_0_31": (5, new)}
        )
        detector = TurnInspector(prior, model, 2)
        self.assertTrue(detector.predict(None).all())
        model.limits["9_0_31"] = 5
        np.testing.assert_array_equal(detector.predict(None), old)
