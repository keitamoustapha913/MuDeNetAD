import unittest

import numpy as np

from normal_parts.luster import (
    features,
    peaks,
    persistence,
    regions,
    sample,
    simulate,
    sums,
)


class TestLuster(unittest.TestCase):
    def test_constant_surface(self):
        im = np.full((64, 80, 3), 100, np.uint8)
        pts, v = peaks(im)
        self.assertEqual(len(pts), 0)
        self.assertEqual(features(sample(im, pts, v)).shape, (0, 54))

    def test_short_flash(self):
        im = np.full((64, 80, 3), 100, np.uint8)
        im[30:33, 40] = 200
        pts = np.array([[31, 40]])
        v = np.array([[0, 1]])
        self.assertEqual(persistence(im, pts, v)[0], 0)
        im[:, 40] = 200
        self.assertGreater(persistence(im, pts, v)[0], 20)

    def test_no_wrap(self):
        im = np.full((64, 80, 3), 100, np.uint8)
        im[:, 0] = 200
        self.assertEqual(len(peaks(im)[0]), 0)
        a = np.zeros((80, 80), "f")
        a[0, 0] = 1
        self.assertEqual(sums(a)[0, 0], 1)
        self.assertEqual(sums(a)[-1, -1], 0)

    def test_synthetic_profiles_repeat(self):
        x = np.full((10, 17, 3), 130, "f")
        a = simulate(x, np.random.default_rng(42))
        np.testing.assert_array_equal(a, simulate(x, np.random.default_rng(42)))
        self.assertTrue((a[:, 8].mean(1) > a[:, 0].mean(1)).all())
        self.assertTrue((x == 130).all())

    def test_extent_follows_orientation(self):
        im = np.full((220, 230, 3), 100, np.uint8)
        im[:, 140:] = [50, 150, 200]
        a = np.zeros(im.shape[:2], "f")
        a[90:125:5, 110] = 1
        masks = regions(im, a)
        self.assertTrue(masks["line"][50, 110])
        self.assertFalse(masks["line"][110, 150])
        b = regions(np.rot90(im), np.rot90(a))
        np.testing.assert_array_equal(np.rot90(masks["line"]), b["line"])

    def test_surface_contrast(self):
        a = np.zeros((100, 100), "f")
        a[30:67:5, 50] = 1
        im = np.full((100, 100, 3), 170, np.uint8)
        self.assertIn("soft", regions(im, a))
        im[:, 50:] = 50
        self.assertNotIn("soft", regions(im, a))

    def test_no_normal_peaks(self):
        from normal_parts.luster import Luster

        im = np.full((2, 80, 80, 3), 100, np.uint8)
        self.assertIsNone(Luster.learn(im, im))

    def test_existing_prediction(self):
        from unittest.mock import Mock

        from normal_parts.luster import LusterInspector

        prior, model = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        inspector = LusterInspector(prior, model)
        self.assertIs(inspector.predict(None), mask)
        model.masks.assert_not_called()
        prior.predict.return_value = np.zeros_like(mask)
        model.masks.return_value = {"body": mask}
        self.assertFalse(inspector.predict(None).any())
        model.masks.return_value = {"soft": mask}
        self.assertIs(inspector.predict(None), mask)
