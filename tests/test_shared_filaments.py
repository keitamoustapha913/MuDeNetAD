import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_filaments as fil


class FilamentTests(unittest.TestCase):
    def test_artificial_mark_is_reproducible_without_mutating_source(self):
        image = np.zeros((96, 96, 3), "B")
        edited, mask = fil.threadedit(image, np.random.default_rng(42))
        again, expected = fil.threadedit(image, np.random.default_rng(42))
        self.assertFalse(image.any())
        self.assertGreater(mask.sum(), 0)
        self.assertGreater(edited[mask > 0].mean(), edited[mask == 0].mean())
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(edited, again)

    def test_disconnected_spikes_do_not_combine(self):
        z = np.zeros((10, 20), "f")
        z[3, 1:4] = 5
        z[3, 4:7] = 1
        z[7, 10] = 9
        result = fil.expand(z, z, 4, 10)
        np.testing.assert_array_equal(result[3], z[3] > 0)
        self.assertFalse(result[7].any())
        self.assertFalse(fil.expand(z, z, 4, 15).any())

    def test_local_response_cannot_expand_into_background(self):
        z = np.full((10, 20), -0.1, "f")
        self.assertFalse(fil.expand(z, z + 2, 1, 1).any())

    def test_separate_calibration_and_controls(self):
        ims = np.zeros((2, 96, 96, 3), "B")
        z = np.zeros((48, 48), "f")
        z[3, 4:6] = 5
        held = z.copy()
        held[28, 20:24] = 3
        with (
            patch.object(fil, "threadtrain", return_value=None),
            patch.object(fil, "response", side_effect=[z, z, held]),
        ):
            model = fil.Filaments.learn(ims, ims[:1], 7)
        self.assertEqual(model.strong, 10)
        self.assertEqual(model.local, 12)
        prior = np.zeros((96, 96), bool)
        with patch.object(fil, "response", return_value=held):
            self.assertFalse(model.options(ims[0], prior)["complete"].any())
        held[28, 24] = 3
        with patch.object(fil, "response", return_value=held):
            result = model.options(ims[0], prior)
        self.assertFalse(result["peak"].any())
        self.assertFalse(result["strong"].any())
        self.assertTrue(result["local"].any())
        self.assertFalse(prior.any())
        prior[0, 0] = True
        self.assertIs(model.options(ims[0], prior)["complete"], prior)

    def test_training_preserves_random_state(self):
        ims = np.zeros((1, 96, 96, 3), "B")
        state = torch.get_rng_state()
        net = fil.threadtrain(ims, 7, steps=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(fil.response(net, ims[0]).shape, (48, 48))
