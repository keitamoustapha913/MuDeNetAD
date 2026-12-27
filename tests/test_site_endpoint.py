import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_endpoint import inspect_mobile, select
from normal_parts.site_endpoint_results import apply


class EndpointTests(unittest.TestCase):
    def test_limit_scales_with_uncertainty(self):
        def choose(size, color=False):
            return select((45, 25, 2), 20, 4, 110, 16, 100, size, color)

        self.assertEqual(choose(125), "box")
        self.assertIsNone(choose(126))
        self.assertIsNone(choose(30, True))
        self.assertEqual(choose(0, True), "box")

    def test_partner_must_be_normal(self):
        self.assertIsNone(select((45, 25, 6), 20, 4, 110, 16, 100, 20, False))
        self.assertIsNone(select((15, 25, 2), 20, 4, 110, 16, 100, 20, False))

    def test_replay_preserves_color_warning(self):
        tip = {
            "half_length": 16,
            "tolerance": 4,
            "expected": [110, 160],
            "limit": 20,
            "images": {"k": [80, [45, 25, 2], {"box": [75, 100]}]},
        }
        colors = {"images": {"k": [80, {"quarter": [10, 20]}]}}
        rows = {"n": {"k": [80, 30, 40]}}
        data = ({"n"}, {"7": {"n": tip}}, {"n": {"core": colors}})
        self.assertEqual(apply(rows, data, "7"), rows)
        colors["images"]["k"][1].clear()
        self.assertEqual(apply(rows, data, "7")["n"]["k"], [80, 75, 100])

    @patch("normal_parts.site_endpoint.refine")
    @patch("normal_parts.site_endpoint.calibrate")
    @patch("normal_parts.site_metal.refine")
    @patch("normal_parts.site_metal.calibrate")
    @patch("normal_parts.site_endpoint.MobileResidue.learn")
    @patch(
        "normal_parts.site_endpoint.discover_route", return_value=("mobile", None, None)
    )
    def test_shared_fit(self, route, learn, metal_fit, metal, tip_fit, tip):
        old = np.zeros(10, bool)
        candidate = ~old
        learn.return_value.options.return_value = {
            "net": candidate,
            "closed": candidate,
        }
        self.assertIs(next(inspect_mobile([], [], [None], [old], 7)), tip.return_value)
        learn.assert_called_once()
        self.assertIs(metal.call_args.args[-1], candidate)
        self.assertIs(tip.call_args.args[-1], metal.return_value)
