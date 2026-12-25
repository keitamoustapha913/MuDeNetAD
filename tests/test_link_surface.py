import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.link_surface import learn, predict, sample
from normal_parts.shared_inventory import SharedInventory


class LinkTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((60, 100, 3), "uint8")
        self.image[20:29, 20:80] = [30, 60, 220]
        middle = np.zeros((60, 60), int)
        middle[20:29] = 2
        middle[20:29, 23:27] = 0
        self.obs = SimpleNamespace(middle=middle, kind=1, start=20)
        self.pair = SimpleNamespace(
            locate=Mock(return_value=(None, np.array([[10, 24], [90, 24]]))),
            observe=Mock(return_value=self.obs),
            align=lambda image: image,
            gap_limit=40,
            density=9,
            matrix=None,
            size=(100, 60),
        )

    def test_interpolate_over_gap(self):
        start, path, strip = sample(self.pair, self.image)
        self.assertEqual(start, 20)
        np.testing.assert_array_equal(path, np.full(60, 24))
        np.testing.assert_array_equal(
            strip, self.image[20:29, 20:80].transpose(1, 0, 2)
        )

    def test_missing_color_or_pair(self):
        self.obs.middle.fill(0)
        self.assertIsNone(sample(self.pair, self.image))
        self.pair.locate.return_value = (None, np.array([[10, 24]]))
        self.assertIsNone(learn(self.pair, [self.image], [], 42))

    def test_map_endpoint_coordinates_back(self):
        def localize(path, obs, out):
            out[24, 3] = 0.95
            return True

        self.pair.matrix = np.array([[1.0, 0, 4], [0, 1, -2]])
        result = predict(self.pair, SimpleNamespace(localize=localize), self.image)
        np.testing.assert_array_equal(np.argwhere(result), [[26, 19]])

    def test_fallback_preserves_prior_alarm(self):
        detector = object.__new__(SharedInventory)
        detector.support = detector.mobile = None
        detector.joint = Mock()
        detector.link_surface = Mock()
        original = np.zeros(self.image.shape[:2], bool)
        original[1, 2] = True
        detector.joint.predict.return_value = (original, "variant_disagreement")
        with patch("normal_parts.link_surface.predict") as check:
            mask, events = detector.predict(self.image)
            check.assert_not_called()
            self.assertEqual(events, ["variant_disagreement"])
            np.testing.assert_array_equal(mask > 0, original)
            detector.joint.predict.return_value = (np.zeros_like(original), None)
            check.return_value = original
            self.assertEqual(detector.predict(self.image)[1], ["link_surface"])
