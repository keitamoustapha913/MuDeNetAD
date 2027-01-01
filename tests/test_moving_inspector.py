import unittest
from unittest.mock import patch

from moving_inspector import prepare
from moving_inspector_audit import verify


class InspectorTests(unittest.TestCase):
    def test_no_inventory_is_an_abstention(self):
        with patch("moving_inspector.PatchSearch.learn", return_value=None):
            self.assertIsNone(prepare([], []))

    def test_check_individual_photos_instead_of_totals(self):
        a, b = [3, 2, 4], [3, 1, 3]
        rows = {"42": {"first": a, "second": b}}
        verify(rows, rows)
        for changed in [{}, {"42": {"first": a}}, {"42": {"first": b, "second": a}}]:
            with self.assertRaises(ValueError):
                verify(changed, rows)
