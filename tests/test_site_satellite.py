import unittest

import numpy as np

from normal_parts.site_satellite import Satellite, codes, fit, optional


class SatelliteTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((80, 120), "B")
        self.labels[25:55, 10:65] = 1
        self.prior = np.zeros_like(self.labels, bool)
        self.model = Satellite(None, [1], np.array([[30, 30]]))

    def test_second_region_not_main(self):
        self.labels[35:45, 80:100] = 1
        _, _, out = self.model.review(self.labels, self.prior)
        self.assertEqual(out.sum(), 200)
        self.assertTrue(out[40, 90])
        self.assertFalse(out[40, 50])

    def test_small_separation(self):
        self.labels[35:45, 67:87] = 1
        raw, closed, out = self.model.review(self.labels, self.prior)
        self.assertEqual(raw.sum(), 200)
        self.assertFalse(closed.any())
        self.assertFalse(out.any())

    def test_optional_one_piece_only(self):
        rows = np.array(
            [
                [[100, 5], [100, 10], [100, 50]],
                [[0, 0], [90, 5], [0, 0]],
                [[0, 0], [80, 10], [0, 0]],
            ]
        )
        np.testing.assert_array_equal(optional(rows), [0])

    def test_protect_prior(self):
        self.prior[5, 5] = True
        self.assertTrue(
            all(a is self.prior for a in self.model.options(None, self.prior))
        )
        self.assertIsNone(Satellite.learn([], [], 7))

    def test_color_encoding(self):
        a = np.zeros((9, 9, 3), "B")
        a[:, :, 1] = 255
        self.assertEqual(codes(a).max(), 0)
        self.assertEqual(codes(255 - a).min(), 4095)
        a //= 2
        np.testing.assert_array_equal(codes(a), codes(a + 30))

    def test_fit_is_repeatable(self):
        im = np.random.default_rng(42).integers(256, size=(30, 30, 3), dtype="B")
        a = fit([im], 42)
        np.testing.assert_array_equal(a, fit([im], 42))
        self.assertGreater(len(np.unique(a)), 1)
