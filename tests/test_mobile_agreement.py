import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.mobile_agreement import calibrate, choose, inventory, predict
from normal_parts.mobile_agreement_results import compare


class AgreementTests(unittest.TestCase):
    def setUp(self):
        self.limits = {"total": 100, "extra": 30}
        self.ev = {"total": 120, "extra": 40}

    def test_both_occupancy_checks_required(self):
        for k in self.ev:
            evidence = {**self.ev, k: self.limits[k]}
            self.assertIsNone(choose(evidence, self.limits, {"closest": 31}, 0))
        self.assertEqual(choose(self.ev, self.limits, {"closest": 31}, 123), "closest")

    def test_pair_can_exclude_unmatched_part(self):
        long = np.zeros((100, 100), bool)
        long[10:20, 10:40] = True
        long[40:50, 10:40] = True
        visible = long.copy()
        visible[70:80, 10:70] = True
        evidence, opts = inventory(visible, long, np.zeros_like(long))
        self.assertEqual(evidence, {"total": 1200, "extra": 600})
        self.assertTrue(opts["closest"][15, 15])
        self.assertTrue(opts["closest"][45, 15])
        self.assertFalse(opts["closest"][75, 15])
        self.assertTrue(opts["pair"][75, 15])
        self.assertEqual(inventory(visible, long, visible & ~long)[1], {})

    def test_match_detached_part_when_it_is_a_duplicate(self):
        long = np.zeros((100, 100), bool)
        long[10:20, 10:40] = True
        long[40:50, 10:70] = True
        visible = long.copy()
        visible[70:80, 10:70] = True
        _, opts = inventory(visible, long, np.zeros_like(long))
        self.assertFalse(opts["closest"][15, 15])
        self.assertTrue(opts["closest"][45, 15])
        self.assertTrue(opts["closest"][75, 15])

    def test_colour_requires_three_sources_and_large_prior(self):
        sizes = {"learned": 12, "color": 6, "net": 40}
        for key in sizes:
            self.assertIsNone(choose(self.limits, self.limits, {**sizes, key: 0}, 30))
        self.assertIsNone(choose(self.ev, self.limits, sizes, 24))
        self.assertEqual(choose(self.ev, self.limits, sizes, 25), "expanded")

    @patch("normal_parts.mobile_agreement.measure")
    def test_validation_maxima(self, measure):
        measure.side_effect = [
            ({"total": 10, "extra": 3}, {}),
            ({"total": 9, "extra": 5}, {}),
        ]
        self.assertEqual(calibrate(None, [1, 2]), {"total": 10, "extra": 5})
        with self.assertRaises(ValueError):
            calibrate(None, [])

    @patch("normal_parts.mobile_agreement.measure")
    def test_live_and_archived_decisions(self, measure):
        colour = Mock()
        mask = np.zeros((30, 30), bool)
        mask[10:13, 10:13] = True
        colour.options.return_value = {"color": mask, "42": mask}
        colour.limits = {"color": 1, "42": 1}
        measure.return_value = (self.ev, {"net": mask})
        result = predict(None, colour, self.limits, 42, None, np.ones_like(mask))
        rows = {"a": {"i": [1, 1, 900]}}
        data = {
            "a": {"limits": self.limits, "images": {"i": [1, self.ev, {"net": [1, 9]}]}}
        }
        colours = {
            "a": [
                colour.limits,
                {"i": [1, {"color": [[1, 9]], "42": [[1, 9], [1, 49], [1, 225]]}]},
            ]
        }
        self.assertEqual(
            compare(rows, data, colours, "42")["a"]["i"], [1, 1, int(result.sum())]
        )
        self.assertEqual(rows["a"]["i"][2], 900)
        colours["a"][1]["i"][0] = 2
        with self.assertRaises(ValueError):
            compare(rows, data, colours, "42")
