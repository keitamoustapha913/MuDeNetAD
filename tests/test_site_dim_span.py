import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_dim_span import DimSpan, describe, fit, overlays


class DimSpanTest(unittest.TestCase):
    def test_features_use_the_inside_and_its_surroundings(self):
        image = np.full((56, 56, 3), 10, "B")
        area = np.zeros(image.shape[:2], bool)
        area[20:32, 20:32] = True
        image[area] = 90
        image[:5] = 180
        row = describe(image, area)
        self.assertEqual(len(row), 13)
        self.assertEqual(row[0], 144)
        self.assertEqual(row[1], 90)
        self.assertEqual(row[9], 10)
        self.assertIsNone(describe(image, ~np.zeros_like(area)))
        self.assertIsNone(describe(image, np.zeros_like(area)))

    def test_synthetic_target_follows_the_transformed_part(self):
        images = np.zeros((2, 240, 240, 3), "B")
        parts = np.full((1, 2, 49, 106), 200, "B")
        outline = np.zeros((2, 49, 106), "B")
        outline[:, 16:32, :50] = 1
        span = SimpleNamespace(dense=(outline,), limits=([50, 50],))
        region = np.zeros(images.shape[1:3], bool)
        region[120, 120] = True
        for image, truth in overlays(images, parts, span, region, 7, opacity=0.3):
            self.assertTrue(truth.any())
            np.testing.assert_array_equal(image[:, :, 0], (truth * 60).astype("B"))
        self.assertFalse(images.any())

    def test_existing_warning_and_calibration_boundary(self):
        review = DimSpan((0, 0, 100, 100), 200, (), 2)
        prior = np.eye(4, dtype=bool)
        blank = np.zeros_like(prior)
        with patch.object(review, "measure", return_value=(2, prior)) as measure:
            self.assertIs(review.predict(None, prior), prior)
            measure.assert_not_called()
            self.assertIs(review.predict(None, blank), blank)
            review.limit = 1
            self.assertIs(review.predict(None, blank), prior)

    def test_no_span_abstains(self):
        self.assertIsNone(DimSpan.learn(SimpleNamespace(span=None), [], [], 7))

    def test_fit_is_repeatable_and_keeps_caller_random_state(self):
        rows = np.array([[0, 1], [1, 1], [2, 1]], dtype="f")
        state = torch.random.get_rng_state()
        first, _, scale = fit(rows, [0.0, 0.5, 1.0], 42)
        second, _, _ = fit(rows, [0.0, 0.5, 1.0], 42)
        self.assertTrue((scale > 0).all())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
