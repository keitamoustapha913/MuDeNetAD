import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_scuff import Scuff, examples, fit, project, score


class ScuffTest(unittest.TestCase):
    def test_examples_are_paired_and_reproducible(self):
        bank = np.full((3, 96, 96, 3), 100, "B")
        x = examples(bank, 7)
        np.testing.assert_array_equal(x, examples(bank, 7))
        self.assertEqual(x.shape, (2, 192, 36))
        self.assertGreater(np.abs(x[0] - x[1]).mean(), 0)
        state = torch.random.get_rng_state()
        net, _, _ = fit(x, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))

    def test_exclude_border_peak_and_project_connected_region(self):
        field = np.zeros((96, 96), "f")
        field[:10, :10] = 12
        field[40:56, 40:56] = 4
        self.assertAlmostEqual(float(score(field).max()), 4)
        mask = project(field, (80, 100), 48, (180, 180))
        self.assertTrue(mask[100, 80])
        self.assertFalse(mask[56, 36])
        self.assertEqual(mask.sum(), 256)

    def test_reject_weak_landmark_and_spare_and_preserve_prior(self):
        mix = Mock()
        mix.crowd.radius = 48
        mix.crowd.detector.locate.return_value = (
            np.array([[50, 50], [100, 100]]),
            np.array([0.0, 3.0]),
        )
        image = np.zeros((150, 150, 3), "B")
        prior = np.zeros(image.shape[:2], bool)
        model = Scuff(None, 1, 1)
        self.assertFalse(model.predict(mix, image, prior).any())
        prior[3, 4] = True
        self.assertIs(model.predict(mix, image, prior), prior)
        mix.crowd.detector.locate.assert_called_once()

    def test_known_center_requires_calibrated_response(self):
        mix = Mock()
        mix.crowd.radius = 48
        mix.crowd.detector.locate.return_value = (
            np.array([[50, 50], [100, 100]]),
            np.array([2.0, 0.0]),
        )
        image = np.zeros((150, 150, 3), "B")
        prior = np.zeros(image.shape[:2], bool)
        model = Scuff(None, 1, 4)
        field = np.zeros((96, 96), "f")
        field[40:56, 40:56] = 4
        with patch("normal_parts.site_scuff.texture.logits", return_value=field):
            self.assertFalse(model.predict(mix, image, prior).any())
            model.limit = 3
            self.assertTrue(model.predict(mix, image, prior)[50, 50])
