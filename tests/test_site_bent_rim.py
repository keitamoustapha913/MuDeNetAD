import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_bent_rim as rim


class BentRimTests(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((3, 128), "f")
        self.args = (96, 96), (48, 48)

    def outline(self):
        return rim.outline(*self.args, self.p, (12, 21), 30)

    def test_no_movement_preserves_previous_decision(self):
        self.assertEqual(self.outline(), (None, None))
        self.p[0, :25] = 1
        self.assertEqual(self.outline(), (None, None))

    def test_whole_ring_requires_outward_motion_on_both_sides_of_gap(self):
        self.p[0, np.arange(-10, 10)] = 1
        self.p[1, 10:22] = 1
        local, final = self.outline()
        np.testing.assert_array_equal(local, final)
        self.assertFalse(final[48, 30])
        self.p[1, -22:-10] = 1
        local, final = self.outline()
        self.assertTrue(final[48, 30])
        self.assertFalse(local[48, 30])
        self.assertFalse(final[48, 48])

    def test_inward_motion_includes_inner_material(self):
        self.p[2, :10] = 1
        local, final = self.outline()
        self.assertTrue(final[48, 58])
        self.assertFalse(final[48, 38])
        np.testing.assert_array_equal(local, final)

    def test_calibration_excludes_unreliable_candidates(self):
        bank = np.zeros((1, 2, 28, 128), "f")
        rows = np.array([[[0.3, 1, 1], [0.8, 2, 2]]])
        predictions = np.zeros((1, 2, 3, 128), "f")
        predictions[0, 0, 1] = 1
        predictions[0, 1, 2, :8] = 1
        with patch.object(rim, "score", return_value=predictions):
            self.assertEqual(rim.calibrate(None, [(bank, rows)], 0.5), 8)
            self.assertTrue(np.isinf(rim.calibrate(None, [(bank, rows)], 0.9)))
