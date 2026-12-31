import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import live_radial as radial


class RadialTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((64, 64, 3), "B")
        self.empty = np.zeros((64, 64), bool)

    def test_require_discovered_centers(self):
        with patch.object(radial.balance, "radial_views", return_value=None):
            self.assertIsNone(radial.fit_radial([], [], 42, None))

    def test_surplus_requires_matching_pixels(self):
        cal = (None, lambda patches: [None], {"threshold": 0.5})
        inventory = SimpleNamespace(resize=lambda im: im[..., 0], calibration=cal)
        typed = self.empty.copy()
        typed[5, 5] = True
        with (
            patch.object(radial.counts, "scan", return_value=np.ones((1, 5, 3))),
            patch.object(radial.counts, "patches", return_value=None),
            patch.object(
                radial.counts, "masks", return_value=(~self.empty, typed, None)
            ),
        ):
            self.assertTrue(radial.surplus(self.image, typed, inventory, 4))
            self.assertFalse(
                radial.surplus(self.image, np.roll(typed, 1, axis=0), inventory, 4)
            )
            self.assertFalse(radial.surplus(self.image, typed, inventory, 5))

    def test_rim_requires_strict_excess(self):
        data = np.zeros((1, 6, 27, 96))
        with (
            patch.object(radial.rim, "measures", return_value=np.ones((1, 6, 3))),
            patch.object(radial.rim, "rim_scores", return_value=np.ones((1, 6))),
            patch.object(radial.rim, "gap_scores") as gaps,
        ):
            self.assertIsNone(
                radial.inspect_rim(self.empty, None, data, (None, None, [1, 1, 1]), 4)
            )
            gaps.assert_not_called()

    def test_prefer_filled_center_and_restore_smaller_outline(self):
        data = np.zeros((1, 6, 27, 96))
        values = np.zeros((1, 6, 3))
        values[0, 2, 0] = 2
        values[0, 0, 1] = 4
        with (
            patch.object(radial.rim, "measures", return_value=values),
            patch.object(radial.rim, "rim_scores", return_value=np.ones((1, 6))),
            patch.object(radial.rim, "gap_scores", return_value=np.zeros((1, 6, 96))),
            patch.object(
                radial.rim, "propose", return_value=(~self.empty, self.empty)
            ) as propose,
        ):
            mask = radial.inspect_rim(
                self.empty, np.zeros((6, 3)), data, (None, None, [1, 1, 1]), 4
            )
            self.assertIs(mask, self.empty)
            self.assertEqual(propose.call_args.args[-1], 0)
