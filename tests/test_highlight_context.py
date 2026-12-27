import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.highlight_context import (
    ContextCheck,
    ContextInspector,
    PairedContext,
    confirmed,
    context,
    practice,
)
from normal_parts.highlight_context_results import accepted
from normal_parts.paired_context_results import verify


class TestContext(unittest.TestCase):
    def test_constant(self):
        im = np.ones((2, 60, 60, 3), np.uint8) * 125
        self.assertEqual(PairedContext(im, im).masks(im[0]), {})
        with self.assertRaises(ValueError):
            PairedContext(im, im, (1, 1, 2, 3))

    def test_border(self):
        im = np.zeros((100, 100, 3), np.uint8)
        im[-1] = 255
        f = context(im, np.array([[0, 0], [20, 20]]))
        np.testing.assert_array_equal(f[0], f[1])

    def test_overlap(self):
        a = np.array([1, 0, 1], bool)
        b = np.array([1, 1, 0], bool)
        self.assertEqual(confirmed({"both": a}, {}), {})
        self.assertEqual(confirmed({"both": a}, {"both": ~a}), {})
        out = confirmed({"both": a}, {"both": b})
        self.assertIs(out["primary"], a)
        np.testing.assert_array_equal(out["intersection"], a & b)
        np.testing.assert_array_equal(out["union"], a | b)

    def test_negative_selection(self):
        im = np.zeros((100, 100, 3), np.uint8)
        im[:50] = 255
        a = np.zeros((100, 100), "f")
        a[25, 25], a[75, 75] = 1, 2
        with patch("normal_parts.highlight_context.votes", return_value={"average": a}):
            bank = practice([im], 42, [])
        self.assertEqual(bank[0].sum(), 0)
        self.assertGreater(bank[1].sum(), 0)

    def test_ignore_legacy_contrast(self):
        model = ContextCheck.__new__(ContextCheck)
        model.nets = [lambda f: f[:, 0:1], lambda f: f[:, 0:1]]
        model.base = Mock()
        model.limits = {"average": 0}
        im = np.full((100, 100, 3), 125, np.uint8)
        im[:, 50:] = 30
        a = np.zeros((100, 100), "f")
        a[48:53, 50] = 1
        with patch("normal_parts.highlight_context.votes", return_value={"average": a}):
            self.assertIn("both", model.masks(im))

    def test_coverage(self):
        old = {"images": {"a": [2, {"average": [1, 1], "body": [1, 3]}]}}
        rec = {"images": {"a": [2, {"both": [1, 3]}]}, "scores": {"a": [0.5, 0.1]}}
        self.assertEqual(accepted(old, rec, 0)["images"], rec["images"])
        self.assertEqual(accepted(old, rec, 0.2)["images"]["a"][1], {})
        rec["scores"]["a"][1] = float("nan")
        with self.assertRaises(ValueError):
            accepted(old, rec, 0)

    def test_replay_integrity(self):
        opts = {
            "primary": [3, 5],
            "secondary": [2, 4],
            "intersection": [2, 3],
            "union": [3, 6],
        }
        record = {"images": {"a": [5, opts]}}
        verify(record)
        opts["union"] = [4, 6]
        with self.assertRaises(ValueError):
            verify(record)

    def test_preserve(self):
        prior, model = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        self.assertIs(ContextInspector(prior, model).predict(None), mask)
        model.masks.assert_not_called()
