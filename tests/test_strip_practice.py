import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.strip_memory import valid
from normal_parts.strip_practice import StripInspector, exercise, signals
from normal_parts.strip_progress import replay


class StripTests(unittest.TestCase):
    def test_examples(self):
        im = np.zeros((49, 211, 3), np.uint8)
        im[14:34, ::2] = 210
        for kind in range(3):
            x, t = exercise(im, 112, np.random.default_rng(42), kind)
            self.assertEqual(x.shape, (48, 64, 3))
            self.assertEqual(bool(t.any()), bool(kind))
            np.testing.assert_array_equal(
                exercise(im, 112, np.random.default_rng(42), kind)[0], x
            )

    def test_peak_and_integrated_signal(self):
        a = np.array([[3, 3, -2, 1]], "f")
        b = np.array([[-2, -1, 5, 0]], "f")
        r = signals([a, b])
        self.assertEqual(r["peak"][:2], (5, 1))
        self.assertEqual(r["mass"][:2], (6, 0))
        self.assertFalse(signals([-abs(a)])["mass"][2].any())

    def test_skip_nonempty_and_unmatched(self):
        prior = SimpleNamespace(route="mobile", predict=lambda im: im)
        mask = np.eye(2, dtype=bool)
        self.assertIs(StripInspector(prior, net=object()).predict(mask), mask)
        axis = SimpleNamespace(expected=np.array([5, 12]), tolerance=1)
        self.assertTrue(valid(axis, [12, 6]))
        self.assertFalse(valid(axis, [12, 7]))

    def test_stricter_limit_and_bad_overlap(self):
        old = {"a": [10, 0, 0]}
        data = {
            "limits": {"train": {"mass": 4, "peak": 4}, "val": {"mass": 2, "peak": 2}},
            "images": {
                "a": {
                    "mass": [4, [10, 5, 6], [10, 0, 0]],
                    "peak": [5, [10, 5, 6], [10, 0, 0]],
                }
            },
        }
        modes = replay(old, old.keys(), data)
        self.assertEqual(modes["mass_both"], old)
        self.assertEqual(modes["mass_val"]["a"], [10, 5, 6])
        data["images"]["a"]["mass"][2] = [10, 1, 1]
        with self.assertRaises(ValueError):
            replay(old, old.keys(), data)
