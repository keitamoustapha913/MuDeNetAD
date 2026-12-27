import json
import lzma
import unittest

import numpy as np

from normal_parts.extent_profile import aligned, tips, training
from normal_parts.extent_vote import choose, merge, report
from normal_parts.logical_scan_results import summarize


class ProfileTest(unittest.TestCase):
    def test_end_pairs_do_not_cross_objects(self):
        x = np.broadcast_to(np.arange(4)[:, None, None], (4, 19, 57))
        result = tips(x)
        np.testing.assert_array_equal(result[:, 0, 0], [0, 1, 2, 3])
        np.testing.assert_array_equal(result[:, 0, -1], [1, 0, 3, 2])

    def test_sampling_matches_linear_ramp(self):
        x = np.broadcast_to(np.arange(57), (2, 19, 57))
        length = np.array([100, 200])
        y = aligned(x, length, 100)
        self.assertEqual(y.shape, (2, 19, 40))
        np.testing.assert_allclose(
            y[0, 0], [4 + 24 * t for t in np.linspace(-0.12, 1.12, 40)], rtol=1e-6
        )
        self.assertEqual(y[1, 0, 0], 0)
        self.assertEqual(y[1, 0, -1], 56)

    def test_single_candidate_does_not_teach_itself(self):
        rows = np.zeros((2, 6))
        rows[:, 0] = 100
        x = np.zeros((2, 19, 57))
        x[0] = 1
        self.assertIsNone(
            training((rows, np.zeros((2, 2)), np.ones((2, 2)), x), np.array([100, 150]))
        )

    def test_choose_by_area_presence_only(self):
        self.assertIsNone(choose([8, 0, 2]))
        self.assertEqual(choose([8, 0, 2], 2), 0)
        self.assertEqual(choose([8, 1, 2]), 1)
        self.assertEqual(choose([1, 100, 999]), 1)
        checks = [{"x": [20, h, 20]} for h in (20, 0, 19)]
        self.assertEqual(merge(checks, 3)["x"], [20, 0, 20])
        with self.assertRaises(ValueError):
            merge([{}, *checks[1:]], 3)

    def test_replay_all_data_and_preserve_round_predictions(self):
        with lzma.open("normal_parts_peak_set_full.xz") as f:
            baseline = json.load(f)
        found = {}
        for name, seed, n, rows in report():
            original = baseline[name][1]
            self.assertEqual(rows.keys(), original.keys())
            for key, values in rows.items():
                base = original[key][1]["presence" + seed]
                if base[2]:
                    self.assertEqual(values, base)
                self.assertEqual(values[0], base[0])
            metric = summarize(rows)
            found[name, seed, n] = (
                metric["clean"],
                metric["logical_anomalies"]["misses"],
            )
        self.assertEqual(
            found,
            {
                ("screw_bag", "42", 2): (5, 42),
                ("screw_bag", "42", 3): (2, 49),
                ("screw_bag", "7", 2): (7, 47),
                ("screw_bag", "7", 3): (2, 55),
            },
        )
