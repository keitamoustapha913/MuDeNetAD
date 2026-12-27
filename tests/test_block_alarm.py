import unittest

import numpy as np

from normal_parts.block_alarm import alarms
from normal_parts.block_alarm_results import verify
from normal_parts.extent_mass_results import read


class AlarmTest(unittest.TestCase):
    def test_isolated_peaks(self):
        x = np.zeros((2, 16, 16))
        x[0, 0, 0] = 8
        x[1, :2, :4] = 2
        scores = alarms(x)
        np.testing.assert_equal(scores["peak"], [8, 2])
        np.testing.assert_equal(scores["area"], [1, 2])
        np.testing.assert_equal(scores["mean"], [8 / 256, 16 / 256])

    def test_preserve_controls(self):
        data = read("block_alarm")
        prior = read("block_predict")
        self.assertEqual(len(verify(data, prior)), 40)
        data["pushpins"]["all7_peak"]["pointing"] += 1
        with self.assertRaises(ValueError):
            verify(data, prior)
