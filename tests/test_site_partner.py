import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_partner import Partner, locate, proposal


class PartnerTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((40, 80, 3), "B")
        self.bridge = Mock(
            axis=0, depth=12, width=2, heights=np.array([10, 20]), pitch=5
        )
        self.bridge.orient = lambda im: im

    @patch("normal_parts.site_partner.ends")
    def test_fragment_height_comes_from_opposite_end(self, ends):
        ends.return_value = [(11, 10, 3, 4), (12, 20, 2, 4), (60, 10, 10, 19)]
        self.assertEqual(proposal(self.bridge, self.image), (8, 17, 12, 22))
        ends.return_value = ends.return_value[:2]
        self.assertIsNone(proposal(self.bridge, self.image))

    def test_local_search_excludes_distant_peak(self):
        field = np.zeros((40, 80), "f")
        field[10:20, 10:22] = 1
        field[10:20, 60:72] = 3
        mask = locate(field, (15, 16, 12, 10), 4)
        np.testing.assert_array_equal(mask, field == 1)
        clipped = locate(field, (0, 0, 12, 10), 0)
        self.assertEqual(clipped.sum(), 30)
        self.assertFalse(clipped[:, -1].any())

    @patch("normal_parts.site_partner.inspect")
    def test_only_replace_on_strong_loss(self, inspect):
        prior = np.zeros(self.image.shape[:2], bool)
        mask = ~prior
        model = Partner(100, None)
        for result in (None, (75, mask, None)):
            inspect.return_value = result
            self.assertIs(model.predict(self.bridge, self.image, prior), prior)
        inspect.return_value = (40, mask, None)
        self.bridge.axis = 1
        self.assertTrue(
            np.array_equal(model.predict(self.bridge, self.image, prior), mask.T)
        )

    @patch("normal_parts.site_partner.inspect")
    def test_requires_observed_supports(self, inspect):
        inspect.return_value = None
        self.assertIsNone(Partner.learn(self.bridge, [self.image], [], 42, "direct"))
        with self.assertRaises(ValueError):
            Partner.learn(self.bridge, [], [], 42, "unknown")
