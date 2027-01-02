import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_texture_body import Body, bodies, coverage, features, train


class BodyTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((80, 170), "B")
        self.x[20:60, 10:31] = 200
        self.x[20:60, 120:141] = 200
        self.x[38:42, 31:120] = 180
        self.detector = Body.__new__(Body)
        self.detector.base = SimpleNamespace(k=9, cut=100, axes=np.eye(2), minimum=50)
        self.detector.active = True
        self.detector.minimum = 0.3
        self.detector.predict = lambda im: im
        self.detector.complete = lambda f: np.array([110, 0, 21, 40])

    def test_texture_observes_two_parts_despite_color_loss(self):
        x = self.x.copy()
        x[:, 120:] = 0
        mask = self.x > 0
        labels, ids, _, _ = bodies(mask, 9)
        np.testing.assert_array_equal(coverage(x, labels, ids, 100), [1, 0])
        damage, missing = self.detector.locate(mask, x, 1)
        self.assertIsNone(missing)
        self.assertTrue(damage[40, 130])
        self.assertEqual(damage.sum(), 840)

    def test_missing_uses_prediction(self):
        x = self.x.copy()
        x[:, 120:] = 0
        damage, missing = self.detector.locate(x > 0, x, 1)
        self.assertIsNone(damage)
        self.assertTrue(missing[40, 130])
        self.assertFalse(missing[40, 20])

    def test_healthy_and_ambiguous_abstain(self):
        self.assertEqual(self.detector.locate(self.x > 0, self.x, 2), (None, None))
        self.assertEqual(self.detector.locate(self.x > 0, self.x * 0, 0), (None, None))
        self.detector.active = False
        self.assertEqual(self.detector.locate(None, None, 1), (None, None))

    def test_no_background_abstains(self):
        self.assertIsNone(train([None], [np.full_like(self.x, 200)], 100, 9, 42))

    def test_grayscale_statistics(self):
        im = np.full((100, 160, 3), 255, "B")
        f = features(im, 9)
        self.assertEqual(f.shape, (50, 80, 4))
        np.testing.assert_allclose(f[20, 20], [1, 1, 1, 0])
