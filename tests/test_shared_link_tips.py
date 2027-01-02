import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_link_tips import (
    Tip,
    TipStudy,
    narrow_start,
    paint,
    tips,
    window,
)


class TipTest(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((91, 221))
        self.p = SimpleNamespace(
            span=160.0,
            along=xx - 110,
            across=yy - 45,
            widths=np.array([45.0, 45.0]),
            path=(abs(yy - 45) <= 2) & (abs(xx - 110) < 50),
        )

    def test_find_narrow_start_after_wide_region(self):
        distances = np.r_[
            np.repeat(np.arange(-10, 14), 25), np.repeat(np.arange(14, 48), 5)
        ]
        self.assertEqual(narrow_start(distances, 15), 14)
        self.assertEqual(narrow_start(np.repeat(np.arange(-4, 30), 4), 15), -4)
        self.assertIsNone(narrow_start(np.repeat(np.arange(-4, 30), 20), 15))

    def test_brightness_invariance(self):
        im = np.zeros((91, 221, 3), "B")
        im[43:48, 45:176] = [80, 200, 250]
        im[43:48, 45:66] //= 2
        ends = tips(np.repeat(np.repeat(im, 2, axis=0), 2, axis=1), self.p, 15, 100)
        self.assertEqual([t.start for t in ends], [15, 15])
        self.assertIsNone(tips(im * 0, self.p, 15, 100))
        self.assertIsNone(tips(im, 1, 15, 100))

    def test_window_rejects_outer_signal(self):
        a = np.zeros((15, 45))
        a[4:10, 8:15] = 10
        a[:, 35:] = 100
        expected = np.zeros_like(a, bool)
        expected[4:10, 8:15] = True
        np.testing.assert_array_equal(window([a, a, a * 0], 15), expected)
        self.assertFalse(window([a * 0], 15).any())

    def test_visible_trace_and_expected_contact(self):
        support = np.zeros_like(self.p.along, bool)
        support[55, 22:65] = True
        ends = [Tip(-8, 10, -1, support), Tip(15, 0, 1, support)]
        terminal = np.zeros((15, 45), bool)
        terminal[4:10, 15:25] = True
        traced = paint(self.p, ends, 0, 15, 15, terminal, True)
        self.assertTrue(traced[55, 22])
        self.assertTrue(traced[45, 21])
        self.assertFalse(traced[45, 110])
        self.assertFalse(traced[45, 190])

    def test_prior_is_preserved(self):
        model = TipStudy.__new__(TipStudy)
        model.methods = ("opposite_tip", "neural_tip")
        self.assertTrue(
            all(v is None for v in model.locate(None, None, np.ones(1)).values())
        )
