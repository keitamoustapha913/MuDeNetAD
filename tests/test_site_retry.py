import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_retry import Retry, extend, restore


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.bridge = Mock(cut=100, axis=0, width=5)
        self.bridge.orient.side_effect = lambda im: im
        self.mask = np.zeros((20, 30), bool)
        self.mask[7:12, :] = True
        self.im = np.zeros((20, 40, 3), "B")

    @patch("normal_parts.site_retry.span")
    @patch("normal_parts.site_retry.inspect_span")
    def test_color(self, inspect, span):
        inspect.return_value = 4, self.mask, None, np.array([20, 60, 30])
        span.return_value = self.mask
        self.assertEqual(restore(self.bridge, self.im)[0], 4)
        span.assert_called_once_with(self.im, 4, 34, 40)
        self.mask[:, 0:5] = False
        self.assertIsNone(restore(self.bridge, self.im))
        inspect.return_value = 4, self.mask, [3, 3], np.ones(3)
        self.assertIsNone(restore(self.bridge, self.im))

    @patch("normal_parts.site_retry.path")
    def test_connected(self, path):
        path.return_value = 4, self.mask
        profile = Mock()
        scores = np.zeros((2, 30))
        scores[1, 6:13] = 1
        scores[1, 18:21] = 2
        profile.score.return_value = scores
        prior = np.zeros(self.im.shape[:2], bool)
        prior[8:11, 13:15] = True
        observed = extend(profile, self.bridge, self.im, prior)
        self.assertEqual(observed.sum(), prior.sum() + 25)
        self.assertTrue(observed[7, 10])
        self.assertFalse(observed[7, 13])
        self.assertFalse(observed[:, 22:].any())
        self.assertEqual(prior.sum(), 6)

    @patch("normal_parts.site_retry.restore", return_value=None)
    def test_calibration(self, restore):
        m = Retry()
        m.bridge = self.bridge
        from normal_parts.path_shift import PathShift

        m.shift = PathShift((), 0, 5, None, 3.0)
        m.calibrate([self.im])
        self.assertEqual(m.repaired.limit, 3.0)
