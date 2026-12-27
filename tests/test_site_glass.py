import unittest
from types import SimpleNamespace
from unittest.mock import patch as mock

import numpy as np

from normal_parts.site_glass import Material, features, patch, regions, wide


class TestMaterial(unittest.TestCase):
    def test_measurements(self):
        image = np.zeros((32, 40, 3), np.uint8)
        image[:, :, 1] = 180
        a = features(image)
        self.assertEqual(a.shape, (5, 11, 14))
        np.testing.assert_allclose(a[2], 180)
        np.testing.assert_allclose(a[0], a[3])
        np.testing.assert_allclose(a[1], 0)

    def test_exchange_keeps_normal_bank_unchanged(self):
        group = np.random.default_rng(42).uniform(0, 255, (10, 5, 40, 48)).astype("f")
        old = group.copy()
        prior = [(group.mean(0), group.std(0) + 6)]
        rng = np.random.default_rng(7)
        positives = 0
        for _ in range(32):
            x, y = patch([group], prior, rng)
            self.assertEqual(x.shape, (15, 24, 24))
            self.assertEqual(y.shape, (24, 24))
            self.assertTrue(np.all(np.isfinite(x)))
            positives += y.any()
        np.testing.assert_array_equal(group, old)
        self.assertGreater(positives, 0)
        self.assertLess(positives, 32)

    def test_padding_preserves_reflected_image_coordinates(self):
        image = np.arange(10000, dtype=np.float32).reshape(100, 100)
        mirror = np.float32([[-1, 0, 60], [0, 1, 25]])
        pose = np.float32([[1, 0, 2], [0, 1, 3]])
        crop, mat = wide(image, mirror, pose, (20, 30), pad=5)
        self.assertEqual(crop.shape, (30, 40))
        self.assertEqual(crop[5, 5], image[28, 58])
        np.testing.assert_array_equal(mat @ [9, 12, 1], [54, 35])

    @mock("normal_parts.site_glass.slices")
    @mock("normal_parts.site_glass.align")
    def test_sampling_stride_in_projection(self, align, slices):
        im = np.zeros((100, 100, 3), np.uint8)
        slices.return_value = [(0, np.float32([[1, 0, 32], [0, 1, 33]]), im[:32, :32])]
        align.return_value = (None, np.eye(2, 3, dtype="f"))
        [(_, feat, mat)] = regions(None, {0: None}, im)
        np.testing.assert_array_equal(mat @ [3, 4, 1], [9, 13])
        self.assertEqual(feat.shape, (5, 32, 32))

    @mock("normal_parts.site_glass.regions")
    @mock("normal_parts.site_glass.scores")
    def test_cutoff_and_growth(self, scores, regions):
        model = Material(
            SimpleNamespace(axis=0, orient=lambda im: im),
            {},
            {0: None},
            None,
            np.ones(3),
        )
        regions.return_value = [(0, None, np.eye(2, 3, dtype="f"))]
        heat = np.zeros((3, 8, 8), "f")
        heat[2, 3, 3] = 1
        values = np.full((3, 8, 8), -2, "f")
        values[2, 3, 3] = 2
        values[2, 3, 4] = -0.5
        values[2, 7, 7] = 2
        scores.return_value = values, heat
        im = np.zeros((8, 8, 3), np.uint8)
        self.assertFalse(model.options(im)["learned"].any())
        heat[2, 3, 3] = 2
        result = model.options(im)
        self.assertEqual(result["learned"].sum(), 2)
        self.assertEqual(result["strict"].sum(), 1)
        self.assertIs(model.refine(im, result["strict"]), result["strict"])
