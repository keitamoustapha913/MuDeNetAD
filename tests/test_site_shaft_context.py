import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_shaft_context as review


class ShaftContextTests(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[[60.0, 60.0], [140.0, 60.0]]])
        self.image = np.zeros((120, 200, 3), "B")

    def test_both_end_views_look_inward(self):
        self.image[:, 60:141] = 255
        patches = review.patches(self.image, self.pair)
        self.assertTrue((patches[:, :, 24, 45] == 255).all())
        self.assertFalse(patches[:, :, 24, 30].any())
        self.assertEqual(review.features(patches).shape, (1, 2, 14))

    def test_only_extend_detected_end_above_limit(self):
        score = np.array([[1.0, 3.0]])
        self.assertIsNone(review.choose((120, 200), self.pair, score, 3, 20))
        mask = review.choose((120, 200), self.pair, score, 2, 20)
        self.assertTrue(mask[60, 155])
        self.assertFalse(mask[60, 45])

    def test_no_candidate_or_incoming_warning_keeps_prediction(self):
        with (
            patch.object(review, "load_normals", return_value=[]),
            patch.object(review, "learn", return_value=[]),
            patch.object(review, "read", return_value=self.image) as read,
        ):
            changes = list(
                review.inspect(Path("."), ["a", "b"], [42, 0], [115, 171], 7)
            )
        self.assertEqual(changes, [(None, None)] * 2)
        read.assert_called_once_with("b")

    def test_control_ignores_shaft_pixels_and_preserves_rng(self):
        batch = np.random.default_rng(42).integers(
            256, size=(6, 2, 49, 81, 3), dtype="B"
        )
        before = torch.random.get_rng_state()
        score = review.fit(batch, batch, 7, context=False)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        changed = batch.copy()
        changed[:, :, :, 45:] = 0
        np.testing.assert_array_equal(score(batch), score(changed))
