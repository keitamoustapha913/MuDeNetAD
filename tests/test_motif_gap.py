import unittest

import numpy as np

from normal_parts.motif_gap import connected, select
from normal_parts.motif_progress import choices


class MotifGapTests(unittest.TestCase):
    def test_isolated_points_do_not_add_together(self):
        field = np.array([[4, 0, 3, 3, 0, 5]], "f")
        value, mask = connected(field)
        self.assertEqual(value, 6)
        np.testing.assert_array_equal(mask, field == 3)
        self.assertFalse(connected(field * 0)[1].any())

    def test_use_stricter_normal_limit_and_preserve_warning(self):
        limits = {
            "train": {"dark_1": 3, "flat_1": 1},
            "val": {"dark_1": 1, "flat_1": 2},
        }
        empty = np.zeros((2, 2), bool)
        mask = np.eye(2, dtype=bool)
        data = {"dark_1": (3, ~mask), "flat_1": (3, mask)}
        np.testing.assert_array_equal(select(empty, limits, data), mask)
        np.testing.assert_array_equal(select(~mask, limits, data), ~mask)
        data["dark_1"] = (4, ~mask)
        np.testing.assert_array_equal(select(empty, limits, data), ~mask)
        rows = {"one": [5, 0, 0]}
        record = {
            "limits": limits,
            "images": {
                "one": {
                    "dark_1": [3, [5, 1, 2], [5, 0, 0]],
                    "flat_1": [3, [5, 2, 2], [5, 0, 0]],
                }
            },
        }
        self.assertEqual(choices(rows, record)[0]["one"], [5, 2, 2])
