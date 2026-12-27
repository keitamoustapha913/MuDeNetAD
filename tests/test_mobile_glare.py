import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.mobile_glare import (
    choose,
    geometry,
    limits_from,
    measure,
    outline,
    predict,
    profile,
    scores,
    strips,
)
from normal_parts.mobile_glare_results import compare


class GlareTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((49, 120), 30, "B")
        self.gray[10:39, :25] = 190
        self.gray[18:31, 25:] = 155
        y, x = np.indices(self.gray.shape)
        self.grid = np.float32(np.dstack([x, y]))

    def test_learn_from_reversed_views(self):
        self.assertEqual(geometry([self.gray, self.gray[:, ::-1]]), (25, 12))
        with self.assertRaises(ValueError):
            geometry([])
        with self.assertRaises(ValueError):
            geometry([np.ones_like(self.gray)])

    def test_narrow_reflection_and_wide_change(self):
        a = self.gray.copy()
        a[22:26, 55:85] = 250
        b = self.gray.copy()
        b[15:34, 55:85] = 220
        normal = scores(measure([(self.gray, None)], (25, 12)))
        narrow = scores(measure([(a, None)], (25, 12)))
        self.assertGreater(narrow["mean"], normal["mean"])
        self.assertEqual(narrow["minimum"], normal["minimum"])
        found = measure([(b, self.grid)], (25, 12))
        self.assertEqual(choose(scores(found), narrow, 0), ("minimum", 0.35))
        self.assertIsNone(choose(scores(found), narrow, 5))
        mask = outline(self.gray.shape, found["minimum"], 12)
        self.assertTrue(mask[24, 70])
        self.assertFalse(mask[24, 8])
        self.assertFalse(mask[24, -1])

    def test_reverse_mapping(self):
        a = self.gray.copy()
        a[15:34, 60:95] = 230
        one = profile(a, self.grid, (25, 12))
        two = profile(a[:, ::-1], self.grid[:, ::-1], (25, 12))
        np.testing.assert_array_equal(one[0]["minimum"], two[0]["minimum"])
        np.testing.assert_array_equal(one[1], two[1])

    def test_no_foreground(self):
        model = Mock()
        model.detector.count = 2
        model.net.raw.return_value = np.zeros((32, 32), "f")
        im = np.zeros((64, 64, 3), "B")
        self.assertEqual(list(strips(model, im)), [])
        prior = np.zeros((64, 64), bool)
        self.assertIs(
            predict(model, (25, 12), {"mean": 10, "minimum": 5}, im, prior), prior
        )
        with self.assertRaises(ValueError):
            limits_from([scores({})])

    def test_replay_validates_and_preserves_prior(self):
        rows = {"group": {"im": [30, 0, 0]}}
        opts = {"minimum": [[20, 40], [18, 30], [10, 20]]}
        data = {
            "group": {
                "cal": [{"mean": 200, "minimum": 80}],
                "images": {"im": [30, {"minimum": 100, "mean": 150}, opts]},
            }
        }
        self.assertEqual(compare(rows, data)["group"]["im"], [30, 18, 30])
        self.assertEqual(rows["group"]["im"], [30, 0, 0])
        opts.clear()
        with self.assertRaises(ValueError):
            compare(rows, data)
