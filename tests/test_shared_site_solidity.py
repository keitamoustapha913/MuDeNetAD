import unittest

import numpy as np

from normal_parts.shared_site_solidity import learn, unusual


class SolidityTest(unittest.TestCase):
    def setUp(self):
        self.healthy = np.zeros((48, 96, 3), "B")
        self.healthy[8:24, 8:16, 1] = 255
        self.healthy[8:16, 16:24, 1] = 255
        self.limits = learn([self.healthy], 90)
        self.extra = self.healthy.copy()
        self.extra[8:24, 48:60, 1] = 255

    def test_only_the_solid_extra_object_is_selected(self):
        found = unusual(self.extra, 90, self.limits, 1)
        np.testing.assert_array_equal(
            found, self.extra[:, :, 1] != self.healthy[:, :, 1]
        )

    def test_replacement_does_not_count_as_surplus(self):
        self.extra[:, :32] = 0
        self.assertFalse(unusual(self.extra, 90, self.limits, 1).any())
        self.assertTrue(unusual(self.extra, 90, self.limits, 1, False).any())

    def test_repeated_healthy_shape_is_preserved(self):
        pair = self.healthy | np.roll(self.healthy, 40, axis=1)
        self.assertFalse(unusual(pair, 90, self.limits, 1).any())

    def test_reject_large_merged_shape(self):
        self.extra[8:24, 60:66, 1] = 255
        self.assertFalse(unusual(self.extra, 90, self.limits, 1).any())
