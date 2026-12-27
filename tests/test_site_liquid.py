import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_liquid import choose, inspect
from normal_parts.site_liquid_results import apply


class LiquidTests(unittest.TestCase):
    def decision(self, **changes):
        args = {
            "area": 20,
            "ratios": [[1, 0.5, 1]],
            "shift": 1,
            "max_shift": 1,
            "tint": set(),
            "sizes": {},
            "printed": 0,
            "noise": 10,
        }
        return choose(**(args | changes))

    def test_require_normal_geometry_and_keep_small_warnings(self):
        self.assertEqual(self.decision(), "clear")
        self.assertIsNone(self.decision(area=10))
        self.assertIsNone(self.decision(shift=2))
        self.assertIsNone(self.decision(ratios=[[0.9, 0.2, 1]]))
        self.assertIsNone(self.decision(ratios=[[1, 0.2, 1.1]]))
        self.assertIsNone(self.decision(tint={"unrestricted"}, sizes={"wide": 10}))
        self.assertEqual(self.decision(tint={"unrestricted", "faint"}), "faint")

    def test_support_controls_extent(self):
        sizes = {"wide": 30, "tight": 12}
        self.assertEqual(self.decision(sizes=sizes), "wide")
        self.assertEqual(self.decision(sizes=sizes, tint={"full"}), "tight")
        self.assertEqual(self.decision(sizes=sizes, area=10), "tight")
        self.assertEqual(self.decision(ratios=[[1, 3, 1]], printed=9), "print")
        self.assertIsNone(self.decision(ratios=[[1, 3, 1]], printed=10))

    @patch("normal_parts.site_liquid.prepare")
    @patch("normal_parts.site_liquid.VariantResidual.learn")
    @patch("normal_parts.site_liquid.Tint.learn")
    def test_live_and_replay(self, tint, net, prepare):
        ref = np.array([[0.4, 0.8, 1, 0, 0], [0.6, 0.9, 2, 1, 1]])
        model = Mock()
        mask = np.arange(100) < 30
        tight = np.arange(100) < 12
        old = np.arange(100) < 20
        model.predict.return_value = [[1, 0.5, 1]], np.zeros_like(old)
        prepare.return_value = model, ref, lambda _: ref
        net.return_value.masks.return_value = {"wide": mask, "tight": tight}
        limits = {"max": [10, 20, 1], "area": 50}
        tint.return_value.limits = limits
        tint.return_value.masks.return_value = {"full": mask}
        self.assertIs(next(inspect([], [], [None], [old], 7)), tight)
        prepare.return_value = None
        self.assertIs(next(inspect([], [], [None], [old], 7)), old)
        rows = {"group": {"image": [20, 2, 20]}}
        b = {"group": {"keys": ["image"], "scores": [*ref, ref[0]], "n": 2}}
        colors = {
            "group": {"limits": limits, "images": {"image": [20, {"full": [15, 30]}]}}
        }
        pixels = {
            "group": {
                "grouped": {
                    "limit": 5,
                    "images": {"image": [20, {"wide": [15, 30], "tight": [11, 12]}]},
                }
            }
        }
        prints = {
            "group": {
                "rotate": {
                    "limits": {"0": [1, 2, 1]},
                    "images": {"image": [20, [[1, 0.5, 1]], 0, 0]},
                }
            }
        }
        self.assertEqual(
            apply(rows, b, colors, pixels, prints)["group"]["image"], [20, 11, 12]
        )
        pixels["group"]["grouped"]["images"]["image"][0] = 19
        with self.assertRaises(ValueError):
            apply(rows, b, colors, pixels, prints)
