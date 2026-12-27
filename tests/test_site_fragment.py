import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_fragment import enlarged, inspect, leftover, limits
from normal_parts.site_fragment_results import apply


class FragmentTests(unittest.TestCase):
    def test_require_scale_and_size_for_weaker_matches(self):
        ref = (0.5, 0.7, 1.25, 1.75)
        self.assertIsNone(enlarged(0.8, 2, 0, 50, 60, ref))
        self.assertIsNone(enlarged(0.6, 1.75, 50, 50, 60, ref))
        self.assertIsNone(enlarged(0.6, 2, 61, 50, 60, ref))
        self.assertEqual(enlarged(0.6, 2, 40, 50, 60, ref), "expanded")
        self.assertEqual(enlarged(0.8, 1.25, 20, 50, 60, ref), "expanded")
        self.assertEqual(limits([[0.4, 1], [0.6, 2]])[2:], (1.5, 1.75))
        with self.assertRaises(ValueError):
            limits([[0.4, float("nan")]])

    def test_darkness_and_spare_location(self):
        ref = (10, 50, 100, 0.8, 2)
        self.assertIsNone(leftover([20, 90, 0.7, 1, False], ref, 0))
        self.assertEqual(leftover([20, 90, 0.9, 1, False], ref, 0), "broad")
        self.assertIsNone(leftover([20, 90, 0.9, 1, False], ref, 1))
        self.assertEqual(leftover([20, 130, 0.7, 3, True], ref, 15), "narrow")
        self.assertEqual(leftover([20, 130, 0.7, 3, True], ref, 25), "padded")
        self.assertIsNone(leftover([20, 130, 0.7, 3, False], ref, 0))

    @patch(
        "normal_parts.site_fragment.discover_route",
        return_value=("spatial", None, None),
    )
    def test_non_mobile_and_length_check(self, route):
        prior = np.zeros((5, 5), bool)
        self.assertIs(next(inspect([], [], [None], [prior], 42)), prior)
        with self.assertRaises(ValueError):
            list(inspect([], [], [], [prior], 42))

    @patch(
        "normal_parts.site_fragment.discover_route", return_value=("mobile", None, None)
    )
    @patch("normal_parts.site_fragment.MobileResidue.learn")
    @patch("normal_parts.site_fragment.zoom.train_zoom")
    @patch(
        "normal_parts.site_fragment.zoom.scan",
        side_effect=[(0.4, 1.5, 0, 0), (0.9, 1.5, 0, 0)],
    )
    @patch("normal_parts.site_fragment.zoom.outlines")
    @patch(
        "normal_parts.site_fragment.fragment.residual",
        return_value=([0, 255, 1, 0, False], None),
    )
    def test_fresh_outline_and_replay(
        self, residual, outlines, scan, train, learn, route
    ):
        learn.return_value.radius = 10
        image = np.zeros((10, 10, 3), np.uint8)
        prior = np.arange(100).reshape(10, 10) < 20
        mask = np.arange(100).reshape(10, 10) < 25
        outlines.return_value = {"learned": prior, "expanded": mask}
        self.assertIs(next(inspect([], [image], [image], [prior], 42)), mask)
        rows = {"n": {"k": [30, 10, 20]}}
        opts = {
            "fixed": [10, 20],
            "wide": [12, 30],
            "learned": [15, 20],
            "expanded": [20, 25],
        }
        a = {"n": {"cal": [0.4], "side": 10, "images": {"k": [30, 0.9, 1.5, opts]}}}
        b = {
            "n": {
                "radius": 10,
                "cal": [[60, 90, 0.8, 0, False]],
                "images": {"k": [30, [0, 255, 1, 0, False], {}]},
            }
        }
        scales = {"n": [[0.4, 1.5]]}
        self.assertEqual(apply(rows, {"n"}, scales, a, b)["n"]["k"], [30, 20, 25])
        self.assertEqual(rows["n"]["k"], [30, 10, 20])
        scales["n"][0][0] = 0.5
        with self.assertRaises(ValueError):
            apply(rows, {"n"}, scales, a, b)
