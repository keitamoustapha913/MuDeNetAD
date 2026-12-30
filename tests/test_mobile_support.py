import unittest

import numpy as np

from normal_parts.mobile_support import envelope, support
from normal_parts.mobile_support_results import choose, extend


class SupportTests(unittest.TestCase):
    def test_partial_match(self):
        image = np.zeros((80, 100), "B")
        parts = [(0.8, np.array([50, 40]), np.array([1.0, 0.0]))]
        image[34:47, 15:86] = 180
        self.assertAlmostEqual(support(image, parts, [40]), 180)
        image[:, 68:] = 0
        self.assertEqual(support(image, parts, [40]), 0)

    def test_envelope(self):
        m = np.zeros((30, 30), bool)
        self.assertFalse(envelope(m).any())
        m[0, 0] = m[20, 0] = m[0, 20] = True
        filled = envelope(m)
        self.assertFalse((m & ~filled).any())
        self.assertTrue(filled[8, 8])
        self.assertFalse(filled[-1, -1])

    def test_keep_local_and_large(self):
        for size in (120, 4000):
            previous = [0, size]
            self.assertTrue(
                all(
                    x == previous
                    for x in choose(previous, [0, 200], [0, 300], protected=False)
                )
            )

    def test_no_truth_in_selection(self):
        for size in (0, 450):
            for hit in (0, 150):
                self.assertEqual(
                    [
                        x[1]
                        for x in choose(
                            [0, size], [hit, 200], [hit, 300], protected=False
                        )
                    ][2:4],
                    [200, 300],
                )

    def test_protect_familiar_extra_or_weak_residual(self):
        for extra, area, expected in [(0.6, 40, 100), (0.4, 30, 100), (0.4, 40, 40)]:
            record = {
                "examples": 25,
                "limit": 10,
                "level": 90,
                "unchecked": 40,
                "extra": 0.5,
                "images": {"a": [100, extra, 8, [[4, area], [5, 60]]]},
            }
            row = extend({"a": (8, [[0, 100]])}, record)["a"]
            self.assertEqual(row[1][-1][1], expected)

    def test_reject_bad_evidence(self):
        record = {
            "examples": 25,
            "extra": 0.5,
            "limit": 10,
            "level": 90,
            "unchecked": 30,
            "images": {},
        }
        for score, core, wide in [
            (90, [1, 20], [1, 40]),
            (100, [1, 10], [1, 40]),
            (100, [5, 20], [4, 40]),
            (100, [1, 20], [5, 21]),
        ]:
            record["images"]["a"] = [score, 0.45, 8, [core, wide]]
            with self.assertRaises(ValueError):
                extend({"a": (8, [[0, 0]])}, record)
