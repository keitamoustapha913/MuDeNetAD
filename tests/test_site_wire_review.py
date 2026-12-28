import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.bridge_surface import split_span
from normal_parts.site_wire_review import Filament, overlap, preserve, profile


class TestWireReview(unittest.TestCase):
    def setUp(self):
        self.b = SimpleNamespace(gap=90, width=10, pitch=30, cut=100)
        self.boxes = [(40, 20, 20, 60), (200, 20, 20, 60)]
        self.im = np.zeros((100, 260, 3), "B")

    def test_inclined_gap(self):
        self.im[30:40, 60:102, 2] = 220
        self.im[50:60, 154:200, 2] = 220
        rect = split_span(self.im, self.boxes, self.b)
        narrow = split_span(self.im, self.boxes, self.b, tapered=True)
        self.assertTrue(narrow[45, 128])
        self.assertFalse(narrow[35, 150])
        self.assertLess(narrow.sum(), rect.sum())

    def test_local_double_width(self):
        self.im[40:50, 60:200, 2] = 220

        def find():
            return overlap(self.im.shape[:2], profile(self.im, self.boxes, self.b), 13)

        self.assertIsNone(find())
        self.im[50:60, 120:150, 2] = 220
        a = find()
        self.assertTrue(a[55, 135])
        self.assertFalse(a[55, 90])
        self.im[50:60, 60:200, 2] = 220
        self.assertIsNone(find())

    def test_skip(self):
        self.assertIsNone(Filament.learn(None, [], [], 42))
        self.assertIsNone(profile(self.im, [], self.b))
        prior = np.ones(self.im.shape[:2], bool)
        self.assertIs(Filament(None, None, 0).options(self.im, prior)[-1], prior)

    def test_localize_broad_span_in_either_orientation(self):
        prior = np.zeros((80, 200), bool)
        prior[32:48, 10:190] = True
        local = np.zeros_like(prior)
        local[36:44, 85:115] = True
        np.testing.assert_array_equal(preserve(prior, local), local)
        np.testing.assert_array_equal(preserve(prior.T, local.T, 1), local.T)

    def test_preserve(self):
        small = np.zeros((40, 60), bool)
        small[5:15, 10:30] = True
        big = small.copy()
        big[5:15, 30:40] = True
        self.assertIs(preserve(big, small), big)
        self.assertIs(preserve(small, big), big)
        self.assertIs(preserve(small, None), small)
