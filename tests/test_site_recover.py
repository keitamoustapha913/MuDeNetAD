import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_recover import learn
from normal_parts.site_recover_results import recover


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "cal": [[1] * 12],
            "images": {"a": [10, [2] * 12, {"combined": [5, 8]}]},
        }

    def test_empty(self):
        self.assertEqual(recover({"a": [10, 0, 0]}, self.record), {"a": [10, 5, 8]})
        original = {"a": [10, 0, 3]}
        self.assertEqual(recover(original, self.record), original)

    def test_invalid(self):
        for record in (
            [10, [1] * 12, {"combined": [1, 1]}],
            [10, [2] * 12, {}],
            [10, [2] * 12, {"combined": [2, 1]}],
        ):
            self.record["images"]["a"] = record
            with self.assertRaises(ValueError):
                recover({"a": [10, 0, 0]}, self.record)

    def test_route(self):
        with (
            patch("normal_parts.site_recover.hairline") as thin,
            patch("normal_parts.site_recover.blemish") as surface,
        ):
            inspect = learn([], [], 42, material_route=False)
            mask = np.ones((4, 4), bool)
            self.assertIs(inspect(None, mask), mask)
            thin.predict.assert_not_called()
            self.assertIs(inspect(None, ~mask), thin.predict.return_value)
            surface.region.assert_not_called()
