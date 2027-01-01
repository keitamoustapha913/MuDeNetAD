import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_opening import Opening, OpeningReview, train_inner


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((90, 90), bool)
        self.model = Opening()
        self.model.pop = SimpleNamespace(count=1, cutoff=4)
        self.model.r = 3
        self.model.lo = 6
        self.model.hi = 12
        self.model.cap = 1
        self.model.spread = 10
        self.model.net = lambda v: np.array([10.0])
        self.peaks = np.array([[8, 20, 20], [5, 65, 65]])
        self.views = np.zeros((2, 20, 32), "f")

    def options(self):
        with patch(
            "normal_parts.shared_opening.sample", return_value=(self.peaks, self.views)
        ):
            return self.model.options(None, self.m)

    def test_confidence(self):
        self.assertTrue(self.options()["selected"][20, 20])
        self.model.net = lambda v: np.array([2.0])
        self.assertTrue(self.options()["raw"].any())
        self.assertFalse(self.options()["selected"].any())

    def test_absent_center(self):
        self.m[55:75, 55:75] = True
        self.m[59:72, 59:72] = False
        opts = self.options()
        self.assertTrue(opts["unrestricted"][65, 65])
        np.testing.assert_array_equal(opts["selected"], self.m)

    def test_extra(self):
        self.m[59:72, 59:72] = True
        self.assertGreater(self.options()["selected"].sum(), self.m.sum())
        self.peaks[1, 0] = 2
        np.testing.assert_array_equal(self.options()["selected"], self.m)

    def test_guards(self):
        self.assertIsNone(Opening.learn([], [], 1))
        self.assertIs(
            OpeningReview(SimpleNamespace(predict=lambda im: self.m), None).predict(
                None
            ),
            self.m,
        )
        self.m[:] = True
        self.assertEqual(self.model.options(None, self.m), {})

    def test_repeat(self):
        bank = np.random.default_rng(42).normal(size=(3, 2, 20, 32)).astype("f")
        before = torch.get_rng_state()
        a = train_inner(bank, 5, 7)(bank)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        np.testing.assert_array_equal(a, train_inner(bank, 5, 7)(bank))
