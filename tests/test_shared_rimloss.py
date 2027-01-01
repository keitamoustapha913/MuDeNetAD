import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_rimloss import Footprint, Inspector


class ExposureTests(unittest.TestCase):
    def setUp(self):
        im = np.full((120, 160, 3), (110, 150, 140), dtype=np.uint8)
        im[10:110, 15:145] = 220
        self.im = im
        self.bg = im[0, 0].copy()
        self.model = Footprint.learn([im] * 4, [im])

    def test_internal_hole_grows_locally(self):
        im = self.im.copy()
        im[40:54, 50:64] = self.bg
        patch, expanded = self.model.options(im)
        self.assertTrue(patch[47, 57])
        self.assertFalse(patch[47, 49])
        self.assertTrue(expanded[47, 49])
        self.assertFalse(expanded[47, 42])
        self.assertFalse(expanded[:10].any())

    def test_thin_strip_and_disconnected_speck(self):
        im = self.im.copy()
        im[15:105, 15:21] = self.bg
        im[30:34, 75:79] = self.bg
        self.assertFalse(self.model.predict(im).any())
        im[50:80, 125:150] = self.bg
        result = self.model.predict(im)
        self.assertTrue(result[65, 132])
        self.assertFalse(result[32, 76])
        self.assertFalse(result[self.model.depth == 0].any())
        self.assertFalse(result[:, 146:].any())

    def test_validation_adapts_tolerance(self):
        im = self.im.copy()
        im[40:54, 50:64] = self.bg
        adapted = Footprint.learn([self.im] * 4, [im])
        self.assertGreater(adapted.limit, self.model.limit)
        self.assertFalse(adapted.predict(im).any())

    def test_variable_corners_or_no_object(self):
        im = self.im.copy()
        im[:10, :10] = 255
        self.assertIsNone(Footprint.learn([im] * 4, [im]))
        im[:] = 100
        self.assertIsNone(Footprint.learn([im] * 4, [im]))

    def test_combine_and_abstain(self):
        im = self.im.copy()
        im[40:54, 50:64] = self.bg
        prior = np.zeros(im.shape[:2], bool)
        prior[1, 2] = True
        base = Mock()
        base.predict.side_effect = lambda image: prior.copy()
        np.testing.assert_array_equal(Inspector(base, None).predict(im), prior)
        combined = Inspector(base, self.model).predict(im)
        self.assertTrue(combined[1, 2] and combined[47, 57])
