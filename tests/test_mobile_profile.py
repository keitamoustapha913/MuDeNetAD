"""Normal profile training, paired evidence and mobile decision precedence."""

import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.mobile_profile import MobileProfile, candidates, describe, fit, paired
from normal_parts.mobile_surface import MobileSurface


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((200, 200, 3), "uint8")
        self.im[65:71] = 210
        self.model = MobileProfile()
        self.model.detector = Mock()
        self.model.box = (0, 0, 180, 180)
        self.model.mean = np.zeros(5, "f")
        self.model.std = np.ones(5, "f")
        self.model.net = Mock()
        self.model.limit = 1.0
        self.lines = np.float32([[[10, 60, 130, 60]], [[120, 55, 10, 55]]])
        self.model.detector.detect.return_value = (self.lines,)

    def test_requires_two_overlapping_edges(self):
        a, b = self.lines[:, 0].reshape(2, 2, 2)
        self.assertTrue(paired(a, b, 10))
        self.assertTrue(paired(a, b[::-1], 10))
        self.assertFalse(paired(a, b + [0, 30], 10))
        self.assertFalse(paired(a, b + [125, 0], 10))
        self.assertFalse(paired(a, b[:, ::-1], 10))
        self.model.detector.detect.return_value = (self.lines[:1],)
        self.assertIsNone(self.model.predict(self.im))
        self.model.net.assert_not_called()

    def test_weaker_score_controls_acceptance(self):
        self.model.net.return_value = torch.tensor([[8.0], [1.0]])
        self.assertIsNone(self.model.predict(self.im))
        self.model.net.return_value = torch.tensor([[8.0], [2.0]])
        result = self.model.predict(self.im)
        self.assertTrue(result[68, 100])
        self.assertFalse(result[78, 100])
        self.model.net.return_value = torch.tensor([[-2.0], [2.0]])
        self.assertIsNone(self.model.predict(self.im))

    def test_texture_varies_independently_of_length(self):
        band = np.full((95, 33), 150, "f")
        a = describe(band, 95, 10)
        band[::2] += 45
        b = describe(band, 95, 10)
        self.assertEqual(a[0], b[0])
        self.assertGreater(b[2], a[2])
        self.assertGreater(b[4], a[4])

    def test_training_is_repeatable_and_does_not_change_input(self):
        data = np.random.default_rng(42).uniform(1, 100, (64, 5)).astype("f")
        copy = data.copy()

        def run():
            net, mean, std = fit(data, 42, steps=4)
            return net(torch.from_numpy((data - mean) / std)).detach().numpy()

        np.testing.assert_array_equal(run(), run())
        np.testing.assert_array_equal(data, copy)
        self.assertIsNone(fit(data[:4], 42))
        self.assertIsNone(fit(np.zeros_like(data), 42))

    def test_blank_or_small_region_abstains(self):
        self.assertEqual(candidates(self.im, (0, 0, 10, 10), self.model.detector), [])
        self.model.detector.detect.assert_not_called()
        self.assertIsNone(
            MobileProfile.learn(np.zeros((200, 200), bool), [self.im], [self.im], 42)
        )

    def test_only_extend_overlapping_evidence(self):
        surface = MobileSurface()
        surface.profile = Mock()
        surface.damage = Mock()
        old = np.zeros((200, 200), bool)
        old[5:20, 5:20] = True
        part = np.zeros_like(old)
        part[15:30, 15:30] = True
        surface.profile.predict.return_value = part
        surface.damage.return_value = old, "unexplained_detail"
        mask, event = surface.predict(self.im, "none")
        np.testing.assert_array_equal(mask, old | part)
        self.assertEqual(event, "unusual_profile")
        surface.damage.return_value = np.roll(old, 50, axis=0), "scene_damage"
        np.testing.assert_array_equal(surface.predict(self.im, "none")[0], part)
        surface.damage.return_value = None
        np.testing.assert_array_equal(surface.predict(self.im, "none")[0], part)
        surface.profile.predict.reset_mock()
        for event in ("missing", "extra", "type_shortage", "missing_other"):
            self.assertIsNone(surface.predict(self.im, event))
        surface.predict(self.im, "none", neural=False)
        surface.damage.return_value = old, "boundary"
        self.assertEqual(surface.predict(self.im, "none")[1], "boundary")
        surface.profile.predict.assert_not_called()
