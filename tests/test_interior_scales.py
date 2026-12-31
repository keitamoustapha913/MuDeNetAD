from unittest import TestCase
from unittest.mock import patch

import numpy as np

from normal_parts import interior_scales as scales


class InteriorScalesTests(TestCase):
    def test_depth_calibration(self):
        mask = np.ones((4, 4), bool)
        with patch.object(scales.flow, "depth", side_effect=lambda x: x):
            self.assertIsNone(scales.margin([np.zeros(mask.shape)], mask))
            d = np.tile([0, 5, 50, 51], (4, 1))
            self.assertEqual(scales.margin([d, d * 2, d * 6], mask), 10)

    def test_fine_trigger_requires_connected_expansion(self):
        z = np.zeros((3, 12, 12), "f")
        z[1, 2, 2] = 1.5
        z[2, 2, 2] = 0.6
        z[2, 2, 8] = 0.8
        self.assertIsNone(scales.choose(z, "broad"))
        np.testing.assert_array_equal(scales.choose(z, "joint"), z[1])
        z[2, 2, 3:8] = 0.4
        np.testing.assert_array_equal(scales.choose(z, "joint"), z[2])
        np.testing.assert_array_equal(scales.choose(z, "fine"), z[1])

    def test_broad_precedence(self):
        z = np.ones((3, 10, 10), "f")
        self.assertIsNone(scales.choose(z, "joint"))
        z[0, 4, 4] = 2
        z[1, 7, 7] = 3
        np.testing.assert_array_equal(scales.choose(z, "joint"), z[0])

    def test_empty_support_cannot_raise_alarm(self):
        self.assertFalse(
            scales.pool(np.ones((2, 12, 12), "f"), np.zeros((12, 12), bool)).any()
        )
