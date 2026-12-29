import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_inventory import Inventory
from normal_parts.site_ragged_edge import RaggedEdge, examples, fit, follow, logits


class RaggedEdgeTest(unittest.TestCase):
    def test_strong_support_must_connect_to_the_warning(self):
        prior = np.zeros((20, 30), bool)
        prior[:, 0] = True
        field = np.zeros_like(prior, dtype="f")
        field[2, 0:15] = 4
        field[2, 9:15] = 6
        field[6, 0:4] = 6
        field[9, 6:20] = 6
        result = follow(prior, field, 5)
        self.assertTrue(result[2, 14])
        self.assertFalse(result[6, 2])
        self.assertFalse(result[9, 10])
        self.assertTrue(result[prior].all())

    def test_no_extension_beyond_window(self):
        prior = np.zeros((30, 30), bool)
        prior[15, 15] = True
        with patch(
            "normal_parts.site_ragged_edge.logits",
            side_effect=lambda model, x: np.full(len(x), 6),
        ):
            result = RaggedEdge(None).predict(np.zeros_like(prior), prior, 9)
        self.assertTrue(result[15, 19])
        self.assertFalse(result[15, 20])

    def test_repeatable_finite_scores(self):
        images = np.full((3, 90, 90, 3), 45, "B")
        x = examples(images, 7)
        np.testing.assert_array_equal(x, examples(images, 7))
        self.assertEqual(x.shape, (2, 300, 15))
        state = torch.random.get_rng_state()
        y = logits(fit(x, 7, steps=3), x)
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(y, logits(fit(x, 7, steps=3), x))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_preserve_other_sources_and_replacements(self):
        detector = Inventory(Mock(), outline=Mock(width=65), ragged_edge=Mock())
        blank = np.zeros((50, 50), bool)
        mask = blank.copy()
        mask[10:20, 10:20] = True
        im = np.zeros((*mask.shape, 3), "B")
        revised = np.roll(mask, 2, axis=0)
        detector.outline.masks.return_value = {"grow9": mask}
        detector.ragged_edge.predict.return_value = revised
        with patch.object(detector, "_inventory", return_value=blank) as base:
            self.assertIs(detector.predict(im), revised)
            base.return_value = mask
            self.assertIs(detector.predict(im), mask)
            base.return_value = blank
            detector.opening_review = Mock()
            detector.opening_review.predict.return_value = revised
            self.assertIs(detector.predict(im), revised)
            detector.ragged_edge.predict.assert_called_once()
