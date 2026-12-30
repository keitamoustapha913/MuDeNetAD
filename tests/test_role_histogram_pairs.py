import unittest

import numpy as np
import torch

from normal_parts.role_histogram_pairs import alarms, features, fit, gains, roles
from normal_parts.role_histogram_pairs_results import extend


class HistogramPairsTest(unittest.TestCase):
    def test_histograms_ignore_detection_order(self):
        image = np.zeros((1, 96, 96, 3), "f")
        image[:, :, :48, 0] = 1
        points = np.array([[[160, 320], [480, 320]]])
        a = features(image, points, 8, points[0])
        b = features(image, points[:, ::-1], 8, points[0])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose((a * a).sum(-1), 1)
        self.assertNotEqual(a[0, 0].argmax(), a[0, 1].argmax())

    def test_learn_correspondence(self):
        train = np.eye(3, dtype="f")[np.arange(90) % 3][:, None].repeat(2, 1)
        state = torch.get_rng_state()
        predict = fit(train, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(roles(gains(train, train, predict)), [0])
        self.assertFalse(len(roles(np.array([[0, 0.4], [0.9, 0]]))))

    def test_conflict_requires_two_plausible_sides(self):
        train = np.array([[[0], [0]], [[1], [1]]])
        x = np.array([[[1], [0]], [[3], [0]], [[1], [1]]])
        errors = np.ones((3, 2, 2))
        errors[2, 0, 1] = 0
        result = alarms(train, train, x, 0, np.zeros((2, 2, 2)), errors)
        np.testing.assert_array_equal(
            result, [[True, True], [False, False], [False, False]]
        )

    def test_fallback_and_audit(self):
        base = {"a": (5, [[2, 4]]), "b": (5, [[0, 0]])}
        images = {key: [5, [[1, 2], [3, 4], [4, 6]]] for key in base}
        record = {"gain": [0.7], "shuffled": [-0.1], "images": images}
        out = extend(base, record)
        self.assertEqual(out["a"][1], [[2, 4]] * 4)
        self.assertEqual(out["b"][1][-1], [4, 6])
        record["gain"] = [0.1]
        with self.assertRaises(ValueError):
            extend(base, record)
