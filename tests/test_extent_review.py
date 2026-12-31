import unittest

import numpy as np
import torch

from extent_audit import changes
from extent_review import closer, describe, segment, simulate


class ExtentTests(unittest.TestCase):
    def test_interventions_reproducible_without_mutating_sources(self):
        image = np.full((64, 96, 3), 128, np.uint8)
        pair = simulate(image, np.random.default_rng(42))
        for a, b in zip(pair, simulate(image, np.random.default_rng(42)), strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertTrue(pair[1].any())
        self.assertTrue((image == 128).all())

    def test_border_crop_and_flat_field(self):
        image = np.full((60, 60, 3), 128, np.uint8)
        field = np.ones((15, 15), np.float32)
        mask = np.zeros(image.shape[:2], bool)
        with self.assertRaises(ValueError):
            describe(image, field, mask)
        mask[:2, :2] = True
        box, features = describe(image, field, mask)
        self.assertEqual(features.shape, (14, 14, 15))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(
            segment(torch.nn.Linear(15, 1), features).shape, mask[box].shape
        )

    def test_log_distance_and_empty_cases(self):
        self.assertTrue(closer(100, 400, 210))
        self.assertFalse(closer(100, 400, 190))
        self.assertFalse(closer(100, 400, 0))
        self.assertFalse(closer(0, 400, 400))

    def test_guard_needs_both_estimates(self):
        base = {"a": [10, 1, 10], "b": [10, 5, 20], "c": [0, 0, 0]}
        fine = {"a": [10, 2, 20], "b": [10, 7, 10], "c": [0, 0, 10]}
        estimates = {"42": {"rows": fine}, "7": {"rows": base}}
        output = changes(base, fine, estimates)
        self.assertEqual(output["guarded"], {})
        self.assertEqual(set(output["larger"]), {"a"})
        estimates["7"]["rows"] = fine
        output = changes(base, fine, estimates)
        self.assertEqual(set(output["guarded"]), {"a"})
        self.assertEqual(set(output["unrestricted"]), {"a", "b"})
        with self.assertRaises(ValueError):
            changes(base, fine, {"42": estimates["42"]})

    def test_inference_uses_first_fit_only_when_both_agree(self):
        from unittest.mock import Mock, patch

        from extent_review import ExtentReview

        review = ExtentReview.__new__(ExtentReview)
        review.context = Mock()
        review.nets = [Mock(), Mock()]
        image = np.zeros((20, 20, 3), "uint8")
        base = np.arange(400).reshape(20, 20) < 50
        proposal = np.arange(400).reshape(20, 20) < 150
        learned = np.arange(400).reshape(20, 20) < 140
        review.context.review.return_value = proposal
        with patch("extent_review.refine", side_effect=[learned, base]):
            self.assertIs(review.review(image, base), base)
        with patch("extent_review.refine", side_effect=[learned, proposal]):
            self.assertIs(review.review(image, base), learned)
        review.context.review.return_value = base
        self.assertIs(review.review(image, base), base)

    def test_excessive_growth_abstains_even_if_closer(self):
        from extent_review import supported

        self.assertTrue(closer(100, 120, 350))
        self.assertFalse(supported(100, 120, 350))
        self.assertTrue(supported(100, 120, 130))
