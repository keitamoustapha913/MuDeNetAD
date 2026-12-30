import unittest

import numpy as np

from normal_parts.mobile_recheck import align_peaks, masks
from normal_parts.mobile_recheck_results import choose


class MobileRecheck(unittest.TestCase):
    def test_alignment_and_outline(self):
        y, x = np.mgrid[-12:13, -12:13]
        template = np.float32((np.hypot(x, y) > 6) & (np.hypot(x, y) < 10))
        image = np.zeros((48, 52), "B")
        image[9:34, 16:41] = template * 200
        centers = align_peaks(image[None], np.array([[[26.0, 23.0, 1.0]]]), template, 1)
        np.testing.assert_array_equal(centers[0, 0, :2], [28, 21])
        disk, change = masks(image.shape, image.shape, centers[0, 0, :2], template)
        self.assertTrue(change.any())
        self.assertFalse((change & ~disk).any())
        self.assertFalse(change[21, 28])

    def test_fragment_requires_a_prior_warning_and_no_other_shortage(self):
        region = [40, 80]
        local = [[2, 10], [1, 3]]

        def review(prev, other, score):
            return choose(prev, region, other, True, [score, 0, 0], [4, 1, 1], local)[
                -1
            ]

        self.assertEqual(review(region, False, 5), local[1])
        self.assertEqual(review(region, True, 5), region)
        self.assertEqual(review([0, 0], False, 5), [0, 0])
        self.assertEqual(review(region, False, 4), region)
        self.assertEqual(review([2, 5], False, 5), [2, 5])

    def test_recentered_type_conflict_requires_familiar_parts(self):
        region = [3, 50]
        local = [[2, 10], [1, 3]]

        def review(prev, penalty, distance):
            return choose(
                prev, region, False, False, [1, penalty, distance], [4, 5, 3], local
            )[-1]

        self.assertEqual(review([0, 0], 6, 2), region)
        self.assertEqual(review([0, 0], 6, 4), [0, 0])
        self.assertEqual(review(region, 6, 4), local[1])
        self.assertEqual(review(region, 3, 2), local[1])
