import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_moving_surface import MovingSurface


class MovingSurfaceTests(unittest.TestCase):
    def test_preserve_earlier_predictions_and_use_first_neural_hit(self):
        blank = np.zeros((8, 8), bool)
        seen = np.eye(8, dtype=bool)
        first, second, third = Mock(), Mock(), Mock()
        first.options.return_value = [seen, blank]
        second.options.return_value = [blank, seen]
        model = MovingSurface([first, second, third])
        self.assertIs(model.predict(None, seen), seen)
        first.options.assert_not_called()
        self.assertIs(model.predict(None, blank), seen)
        third.options.assert_not_called()

    @patch("normal_parts.site_moving_surface.site_exposure")
    def test_abstain_without_exposure_support(self, ex):
        ex.discover.return_value = None
        self.assertIsNone(MovingSurface.learn(None, None, 42))

    @patch("normal_parts.site_moving_surface.site_exposure")
    @patch("normal_parts.site_moving_surface.Furrow")
    @patch("normal_parts.site_moving_surface.Curved")
    @patch("normal_parts.site_moving_surface.Interior")
    def test_share_discovery_and_isolate_training_state(self, spot, curve, line, ex):
        support = ex.discover.return_value
        spot.learn.return_value = None
        curve.learn.return_value.limits = np.array([3.0, 5.0])

        def fit(*args):
            torch.manual_seed(7)
            return Mock()

        line.learn.side_effect = fit
        state = torch.get_rng_state()
        model = MovingSurface.learn("train", "valid", 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for method in (spot, curve, line):
            method.learn.assert_called_once_with(support, "train", "valid", 7)
        self.assertEqual(len(model.checks), 2)
        np.testing.assert_allclose(model.checks[0].limits, [3, 5.5])
