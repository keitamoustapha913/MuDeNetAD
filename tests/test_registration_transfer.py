import unittest

import numpy as np
import torch

from divider_registration import Registration, offset, translate
from shared_registration import Matcher, learn, offsets, signals


class RegisterTest(unittest.TestCase):
    def setUp(self):
        image = np.zeros((100, 150, 3), "B")
        image[20:40, 30:54] = 100
        image[54:80, 86:108] = 230
        self.image = image

    def test_find_camera_displacement_and_put_mask_back(self):
        train = [translate(self.image, (d, -d)) for d in (-1, 0, 1)]
        reg = Registration.fit(train)
        shifted = translate(self.image, (12, -7))
        np.testing.assert_array_equal(reg.estimate(shifted), [12, -7])

        class Mock:
            def predict(inner, image):
                np.testing.assert_array_equal(image, self.image)
                return image[:, :, 0] > 200

        np.testing.assert_array_equal(
            reg.predict(Mock(), shifted), shifted[:, :, 0] > 200
        )
        np.testing.assert_array_equal(reg.low, [-1, -1])
        np.testing.assert_array_equal(reg.high, [1, 1])

    def test_uncertain_signal_and_invalid_size(self):
        self.assertEqual(offset(np.ones(32), np.zeros(32)), 0)
        with self.assertRaises(ValueError):
            offset(np.ones(31), np.ones(32))
        with self.assertRaises(ValueError):
            Matcher.from_profiles([signals(self.image)], 32)

    def test_signed_window_match(self):
        matcher = Matcher.from_profiles([signals(self.image)], 10)
        values = matcher.inputs(signals(translate(self.image, (-6, 7))))
        np.testing.assert_array_equal(values.mean(-1).argmax(-1) - 10, [-6, 7])

    def test_shared_scorer_preserves_rng_and_recognizes_shift(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(size=(100, 9, 10)).astype("f") * 0.02
        y = rng.integers(0, 9, len(samples))
        samples[np.arange(len(y)), y] = 1
        state = torch.get_rng_state()
        net = learn(samples[:80], y[:80], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(offsets(net, samples[80:]), y[80:] - 4)
