import unittest

import numpy as np
import torch

from context_zoom import batch, fit, proposal
from context_zoom_match import match, templates
from context_zoom_report import revise


class ZoomTests(unittest.TestCase):
    def setUp(self):
        mask = np.zeros((15, 15), "uint8")
        mask[3:11, 4:10] = 1
        self.data = (
            np.zeros((2, 80, 80), "f"),
            np.stack([mask, mask]).astype("f") * 200,
            mask,
        )

    def test_scale(self):
        big, y = batch(self.data, np.random.default_rng(42))
        small, z = batch(self.data, np.random.default_rng(42), zoom=False)
        self.assertEqual(big.shape, small.shape)
        self.assertGreater(y.sum(), 2 * z.sum())
        self.assertFalse(y[6:].any())
        self.assertTrue(torch.isfinite(big).all())

    def test_shapes(self):
        im = np.zeros((131, 193, 3), "uint8")
        value, mask = proposal(fit(self.data, 7, steps=2), im)
        self.assertGreaterEqual(value, 0)
        self.assertEqual(mask.shape, im.shape[:2])
        self.assertEqual(match(templates(self.data), im)[1].shape, mask.shape)

    def test_preserve(self):
        before = {"a": [10, 8, 8], "b": [5, 0, 0]}
        after = revise(before, {"a": [2, [10, 1, 1]], "b": [3, [5, 3, 7]]}, 1)
        self.assertEqual(before["a"], after["a"])
        self.assertEqual(after["b"], [5, 3, 7])
        self.assertEqual(before["b"], [5, 0, 0])
        with self.assertRaises(ValueError):
            revise(before, {"b": [1, [5, 2, 2]]}, 1)

    def test_confirmation(self):
        from unittest.mock import patch

        from context_zoom_fit import ScaleReview

        review = ScaleReview()
        review.model = review.bank = None
        review.limit = review.cutoff = 1
        mask = np.ones((5, 5), bool)
        with (
            patch("context_zoom_fit.proposal", return_value=(2, mask)),
            patch("context_zoom_match.match", return_value=(1, mask)),
        ):
            self.assertFalse(review.refine(None, ~mask).any())
            self.assertTrue(review.refine(None, ~mask, confirm=False).all())
            self.assertIs(review.refine(None, mask), mask)

    def test_conflicting_locations(self):
        from unittest.mock import patch

        from context_zoom_fit import ScaleReview

        review = ScaleReview()
        review.model = review.bank = None
        review.limit = review.cutoff = 1
        mask = np.eye(5, dtype=bool)
        prior = np.zeros_like(mask)
        with (
            patch("context_zoom_fit.proposal", return_value=(2, mask)),
            patch("context_zoom_match.match", return_value=(2, ~mask)),
        ):
            self.assertIs(review.refine(None, prior), prior)

    def test_archive(self):
        from context_zoom_report import audit

        counts = {(seed, tag): values for seed, tag, values in audit()}
        for s in ("42", "7"):
            original = counts[s, "prior"]
            corrected = counts[s, "confirmed_first"]
            for i in (0, 2, 3, 4):
                self.assertEqual(corrected[i], original[i])
            for i in (1, 5, 6, 7):
                self.assertGreater(corrected[i], original[i])
