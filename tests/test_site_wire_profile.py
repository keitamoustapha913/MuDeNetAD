import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_wire_profile import (
    WireProfile,
    distribution,
    replace,
    select,
    strip,
)


class WireProfileTests(unittest.TestCase):
    def test_strong_outlier_or_neural_support_for_moderate_change(self):
        d = np.array([3, 4, 4, 5, 6])
        logits = np.array([1, 1, -1, 0, -1])
        np.testing.assert_array_equal(select(d, logits, "fused"), [0, 1, 0, 0, 1])
        np.testing.assert_array_equal(select(d, None, "direct"), [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(select(d, logits, "neural"), [1, 1, 0, 0, 0])

    def test_smaller_proposal_must_disagree_with_old_location(self):
        previous = np.arange(20) < 10
        self.assertFalse(replace(previous, np.arange(20) < 8))
        self.assertFalse(replace(previous, np.arange(20) >= 14))
        self.assertTrue(replace(previous, np.arange(20) >= 12))
        self.assertTrue(replace(previous, np.arange(20) < 11))

    def test_regularized_profile_for_flat_material(self):
        center, precision = distribution([np.full((100, 5, 3), 100, np.uint8)])
        np.testing.assert_array_equal(center, 100)
        self.assertTrue(np.isfinite(precision).all())
        np.testing.assert_allclose(precision[0], np.eye(3) / 10)

    @patch("normal_parts.site_wire_profile.fragments")
    @patch("normal_parts.site_wire_profile.Attachment.locate", return_value=None)
    def test_fragment_recovery_only_during_prediction(self, locate, fragments):
        section = Mock()
        section.bridge.width = 2
        image = np.zeros((20, 90, 3), np.uint8)
        fragments.return_value = (5, np.full(80, 10), image)
        self.assertIsNone(strip(image, section, False))
        fragments.assert_not_called()
        obs, y, x, _ = strip(image, section, True)
        self.assertEqual(obs.shape, (80, 5, 3))
        self.assertEqual((y[0, 0], x[-1, 0]), (8, 84))

    @patch("normal_parts.site_wire_profile.strip")
    def test_reproject_rotated_material_and_ignore_remote_outliers(self, extract):
        section = Mock()
        section.bridge.width = 2
        section.bridge.axis = 1
        obs = np.zeros((100, 5, 3), np.uint8)
        obs[40:45, 2] = 100
        obs[80:90, 2] = 100
        y = np.broadcast_to(np.arange(8, 13), (100, 5))
        x = np.arange(100)[:, None]
        extract.return_value = obs, y, x, 0
        model = WireProfile(
            section,
            {0: (np.zeros((5, 3)), np.tile(np.eye(3), (5, 1, 1)))},
            None,
            "direct",
        )
        prior = np.zeros((100, 20), bool)
        self.assertIs(model.predict(None, prior), prior)
        prior[42, 10] = True
        expected = np.zeros_like(prior)
        expected[40:45, 10] = True
        np.testing.assert_array_equal(model.predict(None, prior), expected)
        prior[:] = True
        self.assertIs(model.predict(None, prior), prior)
