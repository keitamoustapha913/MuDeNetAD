import unittest
from unittest.mock import patch

from normal_parts.mobile_wear import choose
from normal_parts.site_wear import inspect


class WearTest(unittest.TestCase):
    @patch(
        "normal_parts.site_wear.discover_route", return_value=("spatial", None, None)
    )
    def test_skip(self, route):
        self.assertEqual(list(inspect([], [], [1, 2], [3, 4], 42)), [3, 4])

    @patch("normal_parts.site_wear.discover_route", return_value=("mobile", None, None))
    @patch("normal_parts.site_wear.MobileExtent.learn", return_value=None)
    def test_no_pair(self, learn, route):
        self.assertEqual(list(inspect([], [], [1], [2], 7)), [2])

    def test_large_inventory_warning_survives(self):
        args = ([1, 1, [10, 10]], [10, 20], 2, {"full": 50})
        self.assertEqual(choose(*args, 100), "full")
        self.assertIsNone(choose(*args, 101))
        self.assertIsNone(choose(*args, 0, "surface"))
