import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.scale_coherence import (
    Coherence,
    VerifiedCoherence,
    deficit,
    descriptors,
    evidence,
    outline,
    perturb,
)


class TestCoherence(unittest.TestCase):
    def test_features_finite(self):
        image = np.full((64, 80, 3), 255, np.uint8)
        f = descriptors(image)
        self.assertEqual(f.shape, (16, 20, 23))
        self.assertTrue(np.isfinite(f).all())

    def test_position_corruption_keeps_appearance_intact(self):
        x = torch.arange(16 * 23).reshape(16, 23)
        y = perturb(x, "position")
        torch.testing.assert_close(y[:, :8], x[:, :8])
        torch.testing.assert_close(y[:, 8:], x.roll(4, 0)[:, 8:])

    def test_same_component_required(self):
        a = np.zeros((80, 80), "f")
        a[5:20, 5:20] = 3
        a[55:70, 55:70] = 2
        ref = np.zeros_like(a)
        ref[:40] = 4
        labels, values = evidence(a, ref)
        self.assertEqual(values["mass"].argmax(), labels[10, 10])
        self.assertEqual(values["joint"].argmax(), labels[60, 60])
        self.assertEqual(values["joint"][0], 0)

    def test_fractional_deficit(self):
        with patch(
            "normal_parts.scale_coherence.contrast",
            return_value=np.array([[4.0, 5.0, 8.0, 0.0]]),
        ):
            loss = deficit(np.array([[8.0, 10.0, 4.0, 0.0]]), None)
            np.testing.assert_array_equal(loss, [[1.0, 1.0, 0.0, 0.0]])

    def test_outline_preserves_core_and_stops_at_boundary(self):
        image = np.zeros((50, 50, 3), np.uint8)
        image[:, 30:] = 255
        mask = np.zeros(image.shape[:2], bool)
        mask[18:26, 18:26] = True
        result = outline(image, mask)
        self.assertTrue(result[mask].all())
        self.assertTrue(result[16, 20])
        self.assertFalse(result[20, 34])

    def test_majority_overlap(self):
        model = VerifiedCoherence.__new__(VerifiedCoherence)
        model.limits = {"loss": 1}
        model.lower = None
        image = np.zeros((40, 40, 3), np.uint8)
        mask = np.ones((40, 40), bool)
        loss = np.zeros((10, 10))
        with (
            patch.object(Coherence, "masks", side_effect=lambda im: {"joint": mask}),
            patch("normal_parts.scale_coherence.deficit", return_value=loss),
        ):
            loss[:5] = 2
            self.assertNotIn("supported", model.masks(image))
            loss[5] = 2
            self.assertIn("supported", model.masks(image))

    def test_existing_mask_preserved(self):
        from unittest.mock import Mock

        from normal_parts.scale_coherence import CoherenceInspector

        prior, model = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        inspector = CoherenceInspector(prior, model)
        self.assertIs(inspector.predict(None), mask)
        model.masks.assert_not_called()
        prior.predict.return_value = ~mask & mask
        model.masks.return_value = {"joint": mask}
        self.assertFalse(inspector.predict(None).any())
        model.masks.return_value = {"supported": mask}
        self.assertIs(inspector.predict(None), mask)
