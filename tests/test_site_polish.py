import unittest

import numpy as np

from normal_parts.site_polish import choose, guided
from normal_parts.site_polish_results import apply


class PolishTest(unittest.TestCase):
    def test_require_two_growth_signals(self):
        sizes = {"before": 10, "neural": 11, "guided": 11}
        self.assertEqual(choose(sizes, "hull"), "guided")
        self.assertEqual(choose(sizes, "copy"), "before")
        for key in ("neural", "guided"):
            self.assertEqual(choose({**sizes, key: 9}, "hull"), "before")

    def test_no_seed(self):
        a = np.eye(16, dtype=bool)
        self.assertIs(guided(np.zeros((16, 16, 3), "B"), a, np.zeros(a.shape)), a)

    def test_replay_checks(self):
        d = {"a": [10, 2, 4]}
        selected = {"a": "hull"}
        opts = {"before": [2, 4], "neural": [3, 6], "guided": [5, 7]}
        records = {"a": [10, "hull", opts]}
        self.assertEqual(apply(d, records, selected)["a"], [10, 5, 7])
        self.assertEqual(d["a"], [10, 2, 4])
        with self.assertRaises(ValueError):
            apply(d, {}, selected)
        with self.assertRaises(ValueError):
            apply(d, records, {"a": "net"})
        opts["guided"] = [8, 7]
        with self.assertRaises(ValueError):
            apply(d, records, selected)
