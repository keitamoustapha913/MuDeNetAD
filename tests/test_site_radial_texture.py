import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from normal_parts.site_radial_texture import RadialTexture
from normal_parts.site_tile_texture import Limit


class RadialTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((10, 12), bool)
        self.mask[:, :2] = False
        self.prior = self.mask.repeat(4, 0).repeat(4, 1)
        self.region = self.prior.copy()
        self.f = np.zeros(self.mask.shape, "f")
        self.f[3:5, 3:5] = 4
        self.detector = Mock()
        self.crowd = SimpleNamespace(detector=self.detector, limit=0, part=self.region)
        self.check = RadialTexture(
            SimpleNamespace(crowd=self.crowd),
            self.region,
            self.mask,
            None,
            Limit(3, 3),
            1,
            2,
            5,
        )

    def test_require_peak_and_area_for_new_warning(self):
        blank = np.zeros_like(self.prior)
        *_, area, peak = self.check.review(blank, self.f)
        self.assertEqual(area.sum(), 64)
        self.assertIs(peak, blank)
        self.f[3, 3] = 6
        self.assertEqual(self.check.review(blank, self.f)[-1].sum(), 64)
        self.f[4, 4] = 2
        self.assertIs(self.check.review(blank, self.f)[-1], blank)

    def test_keep_outside_warning_and_protect_broad_changes(self):
        self.prior[1, 1] = True
        self.f[6, 6] = 1.5
        wide, patch, *_ = self.check.review(self.prior, self.f)
        self.assertEqual(wide.sum(), 81)
        self.assertEqual(patch.sum(), 65)
        self.assertTrue(patch[1, 1])
        self.f[:] = 4
        self.assertIs(self.check.review(self.prior, self.f)[-1], self.prior)

    def test_skip_partial_and_invalid_inventory(self):
        partial = self.prior.copy()
        partial[2, :] = False
        self.assertIs(self.check.options(None, partial)[-1], partial)
        self.detector.locate.assert_not_called()
        for scores in ([1, 1, 1], [1, -1, -1]):
            self.detector.locate.return_value = ([10, 14, 18], [10, 14, 18], scores)
            self.assertIs(self.check.options(None, self.prior)[-1], self.prior)

    def test_no_assortment(self):
        self.assertIsNone(RadialTexture.learn(None, None, None, None, 7))
