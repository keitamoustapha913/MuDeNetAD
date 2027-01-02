import unittest

import numpy as np

from normal_parts import shared_patch_shaft as shaft


class ShaftTests(unittest.TestCase):
    def test_contiguous_extent_ignores_isolated_bright_return(self):
        evidence = np.array([[0, 1, 1, 1, -1, -1, -1, 1]])
        self.assertEqual(shaft.decode(evidence, 1)[0], 4)

    def test_period_is_measured_from_aligned_columns(self):
        x = np.zeros((4, 2, 8, 180), "f")
        x[:, :, 1:3] = 1 + np.cos(2 * np.pi * np.arange(180) / 5)
        self.assertAlmostEqual(
            shaft.frequency(x, np.array([100, 150]), 10), 0.2, places=3
        )

    def test_tip_is_distinct_from_neighboring_landmark(self):
        flags = shaft.distinct(
            np.array([[0, 0], [10, 0]]),
            np.array([[1, 0], [0, 1]]),
            np.array([9, 10]),
            2,
        )
        np.testing.assert_array_equal(flags, [False, True])

    def test_reversed_duplicate_and_weak_texture_are_rejected(self):
        p = np.array([[[0, 0], [10, 0]]] * 3)
        v = np.array([[[1, 0], [1, 0]], [[1, 0], [-1, 0]], [[1, 0], [1, 0]]])
        x = np.ones((3, 2, 8, 24), "f")
        x[2, 0, 5:7] = 0
        data = np.array([14, 18]), 2, p, v, None, None, x
        np.testing.assert_array_equal(
            shaft.verified(data, np.full((3, 2), 10), 1), [True, False, False]
        )

    def test_orientation_of_replacement_mask_follows_axis(self):
        p = np.array([10, 10])
        x = shaft.draw((40, 40), p, np.array([1, 0]), 4, 12, 2)
        y = shaft.draw((40, 40), p, np.array([0, 1]), 4, 12, 2)
        np.testing.assert_array_equal(x.T, y)
        self.assertTrue(x[10, 18])
        self.assertFalse(x[10, 10])

    def test_missing_length_evidence_skips_fit(self):
        x = np.zeros((5, 2, 8, 180), "f")
        data = np.array([90, 140]), 12, None, None, None, None, x
        self.assertIsNone(shaft.infer(data, 3, 4, 42))

    def test_single_size_inventory_does_not_trigger_pair_comparison(self):
        self.assertIsNone(shaft.review([], ([(33, 2)],), 96, 156, 42))
