import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_local_mix as mix


class LocalMixTests(unittest.TestCase):
    def test_require_concentration_and_separation(self):
        labels = np.indices((32, 32))[1] // 16
        rows = np.zeros((10, 4, 3))
        rows[:, :3, 2] = 5
        self.assertTrue(mix.concentrated(rows, 3, labels.ravel()))
        rows[:, 2, 0] = 90
        self.assertFalse(mix.concentrated(rows, 3, labels.ravel()))
        rows[:, 2, 0] = 10
        rows[:, -1, 2] = 5
        self.assertFalse(mix.concentrated(rows, 3, labels.ravel()))

    def test_count_and_healthy_thresholds_are_independent_of_test_batch(self):
        points = np.zeros((7, 4, 3))
        points[:, :3, 2] = 2
        points[:2, -1, 2] = 1
        points[4, 2, 2] = 1
        points[5, -1, 2] = 2
        errors = np.array([0.6, 0.2, 0.6, 0.7, 0.8, 0.9, 1.0])
        expected = [
            [True, False],
            [True, True],
            [False, False],
            [False, False],
            [True, True],
        ]
        np.testing.assert_array_equal(mix.alarms(points, errors, 1, 1), expected)
        np.testing.assert_array_equal(
            mix.alarms(points[:4], errors[:4], 1, 1), expected[:2]
        )

    def test_unqualified_products_skip_training(self):
        with patch.object(mix.landmarks.AreaNet, "fit") as fit:
            result = mix.compare(None, np.zeros(7), 2, 2, 42)
            fit.assert_not_called()
        self.assertEqual(result.shape, (3, 2, 128, 128))
        self.assertFalse(result.any())

    def test_decline_collapsed_or_uninformative_partition(self):
        model = SimpleNamespace(radius=6, count=3)
        with (
            patch.object(mix.landmarks.AreaNet, "fit", return_value=model),
            patch.object(mix.site_crowd, "locate", return_value=np.zeros((4, 4, 3))),
            patch.object(mix.site_crowd, "interiorvec", return_value=np.ones((3, 2))),
            patch.object(mix.peak_set, "analyze") as analyze,
        ):
            for expected, control in [(0, 0.2), (3, 0.2), (1, 0.9)]:
                analyze.side_effect = [(None, expected, 0.9), (None, 1, control)]
                self.assertFalse(mix.compare((), np.zeros(4), 2, 1, 42).any())
