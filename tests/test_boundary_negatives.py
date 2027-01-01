import unittest
from unittest.mock import patch

import numpy as np

from boundary_negative_check import review
from boundary_negatives import intact
from boundary_utility import gain


class NegativeTest(unittest.TestCase):
    def test_trimming_a_complete_mark_hurts(self):
        for thin in [False, True]:
            rng = np.random.default_rng(42)
            for _ in range(10):
                image, m = intact(np.zeros((64, 64, 3), "B"), rng, thin)
                self.assertEqual(image.dtype, np.uint8)
                self.assertGreater(m.sum(), 1)
                edited = m.copy()
                edited[tuple(np.argwhere(m)[0])] = False
                self.assertLess(gain(m, edited, m), 0)

    def test_decisions_cannot_create_new_edits(self):
        im = np.zeros((20, 20, 3), "B")
        m = np.eye(20, dtype=bool)
        edited = m.copy()
        edited[0, 0] = False
        with (
            patch("boundary_negative_check.proposals", return_value={"trim95": edited}),
            patch("boundary_negative_check.decide", side_effect=[0.5, 0.9, 0.95]),
        ):
            out = review(None, {"a": None, "b": None, "c": None}, im, m)
        self.assertIs(out["a"], m)
        self.assertIs(out["b"], m)
        self.assertIs(out["c"], edited)
