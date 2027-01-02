import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_dense_repair as repair


class TintTest(unittest.TestCase):
    def test_extra_healthy_photos_control_each_limit(self):
        area = np.ones((5, 5), bool)
        with (
            patch.object(repair, "samples", return_value=(None, [1, 0])),
            patch.object(repair, "train"),
            patch.object(repair, "reference"),
            patch.object(repair, "read", return_value=9),
            patch.object(
                repair.Shade, "rank", side_effect=lambda x: ((x, None), (10 - x, None))
            ),
        ):
            shade = repair.calibrate([4], [1], ["extra"], area, 1, 7)
        np.testing.assert_array_equal(shade.limits, [9, 9])

    def test_no_training_examples_disables_color_model(self):
        with patch.object(repair, "samples", return_value=None):
            self.assertIsNone(repair.calibrate([], [], [], None, 1, 7))

    def test_color_overrides_only_supported_photos(self):
        area = np.ones((2, 2), bool)
        local = np.eye(2, dtype=bool)
        stain = ~local
        blank = np.zeros_like(area)
        variants = [("obscured", 0, {0: local, 1: local}), ("joint", 1, {1: local})]
        with (
            patch.object(repair, "corrections", return_value=variants),
            patch.object(repair, "calibrate") as calibrate,
        ):
            shade = calibrate.return_value
            shade.limits = [10, 20]
            shade.options.side_effect = [
                {"raw": blank, "neural": stain, "complete": stain},
                {"raw": blank, "neural": blank, "complete": blank},
            ]
            rows = list(
                repair.repair(
                    [0, 1],
                    [0, 1],
                    None,
                    1,
                    7,
                    2,
                    42,
                    area,
                    None,
                    None,
                    None,
                    0.9,
                    extra=[],
                )
            )
        self.assertEqual(len(rows), 4)
        self.assertIs(rows[0][2][0], local)
        self.assertIs(rows[1][2][0], stain)
        self.assertIs(rows[2][2][1], local)
        self.assertIs(rows[3][2][0], stain)
        self.assertEqual(set(variants[1][2]), {1})
