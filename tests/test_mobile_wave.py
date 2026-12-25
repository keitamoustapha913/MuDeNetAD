import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.mobile_wave import MobileWave, evidence, train, wave
from normal_parts.shared_inventory import SharedInventory
from normal_parts.wave_check import probe


class WaveTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((160, 176, 3), 75, "uint8")
        self.box = (0, 0, 176, 160)

    def test_wave_edit_is_local_and_repeatable(self):
        crop = self.image[:96, :96]
        a, m = wave(None, crop, np.random.default_rng(42))
        b, n = wave(None, crop, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(m, n)
        self.assertTrue(m.any())
        self.assertTrue((m == 0).any())
        self.assertFalse(np.array_equal(a, crop))
        self.assertTrue((self.image == 75).all())
        self.assertEqual(evidence(a).shape, crop.shape)

    def test_control_keeps_shape_and_histogram(self):
        a, b, m = probe(self.image, self.box, 10, np.random.default_rng(7))
        np.testing.assert_array_equal(a[~m], self.image[~m])
        np.testing.assert_array_equal(b[~m], self.image[~m])
        np.testing.assert_array_equal(np.sort(a[m], 0), np.sort(b[m], 0))
        self.assertFalse(np.array_equal(a, b))

    def test_training_repeatability(self):
        a, b = [train(self.image[None], self.box, 42, steps=2) for _ in range(2)]
        for k, t in a.state_dict().items():
            self.assertTrue(torch.equal(t, b.state_dict()[k]))

    def test_fit_and_brightness_control(self):
        net = Mock()
        z = torch.full((1, 80, 88), -5.0)
        net.return_value = z
        with patch("normal_parts.mobile_wave.train", return_value=net):
            model = MobileWave.learn(self.image[None], [self.image], self.box, 10, 7)
        self.assertEqual(model.brightness, 75)
        self.assertIsNone(model.predict(self.image))
        z[:, 30:50, 30:50] = 5
        self.assertIsNone(model.predict(self.image))
        self.assertTrue(model.predict(self.image - 25)[80, 80])
        self.assertIsNone(
            MobileWave.learn(self.image[None], [self.image], (0, 0, 80, 90), 10, 7)
        )

    def test_isolated_limit_checks_both_sets_of_landmarks(self):
        model = MobileWave()
        model.limit = 5
        model.brightness = 90
        mobile = Mock(radius=10)
        mask = np.zeros(self.image.shape[:2], bool)
        mask[50:60, 50:60] = True
        model.segment = Mock(return_value=mask)
        far = np.array([[10, 10], [50, 50]])
        near = np.array([[40, 50], [50, 50]])
        mobile.landmarks.locate.return_value = (far, None)
        mobile.locate.return_value = far
        model.response = Mock(side_effect=[
            (s, (55, 55), None) for s in (1, 2, 2, 3, 3, 3, 6, 6)
        ])
        model.calibrate_free(mobile, [self.image], [self.image])
        self.assertEqual(model.free_limit, 2)
        self.assertIsNone(model.predict(self.image))
        self.assertIs(model.predict(self.image), mask)
        mobile.locate.return_value = near
        self.assertIsNone(model.predict(self.image))
        mobile.locate.return_value = far
        mobile.landmarks.locate.return_value = (near, None)
        self.assertIsNone(model.predict(self.image))
        self.assertIs(model.predict(self.image), mask)
        self.assertIsNone(model.predict(self.image + 20))

    def test_no_isolated_examples_keeps_original_limit(self):
        model = MobileWave()
        model.limit = 5
        model.response = Mock(return_value=(4, (55, 55), None))
        model.segment = Mock(return_value=None)
        model.calibrate_free(Mock(), [self.image], [])
        self.assertIsNone(model.free_limit)
        model.segment.reset_mock()
        self.assertIsNone(model.predict(self.image))
        model.segment.assert_not_called()

    def test_fallback_preserves_existing_alerts(self):
        model = object.__new__(SharedInventory)
        model.mobile = Mock()
        model.pair = None
        model.wave = Mock()
        mask = np.zeros(self.image.shape[:2], bool)
        model.mobile.predict.return_value = mask, "none"
        model.transplant = Mock()
        model.transplant.predict.return_value = ~mask
        self.assertEqual(model.predict(self.image)[1], ["transplanted_texture"])
        model.wave.predict.assert_not_called()
        model.transplant.predict.return_value = None
        model.wave.predict.return_value = ~mask
        self.assertEqual(model.predict(self.image)[1], ["periodic_texture"])
