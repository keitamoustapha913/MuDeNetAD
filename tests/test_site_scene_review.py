import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_frame_pose as frame
from normal_parts import site_part_deviation as deviation
from normal_parts import site_scene_blend as blend
from normal_parts import site_variant_templates as variants


class SceneReviewTest(unittest.TestCase):
    def setUp(self):
        self.part = SimpleNamespace(
            anchor=np.array([80, 80]),
            box=(54, 56, 52, 48),
            half=(15, 13),
            poses=np.array([[80, 80]] * 8),
            displacement=np.array([3, 3]),
            floor=0.8,
        )
        self.train = np.full((8, 160, 160, 3), 170, "B")
        self.labels = np.arange(8) % 2

    def test_flat_frame_declines(self):
        self.assertIsNone(frame.fit(self.train, self.part, np.ones((26, 30), bool)))

    def test_visible_frame_restricts_warning_to_missing_center(self):
        for im in self.train:
            cv.rectangle(im, (56, 58), (104, 102), (20, 20, 20), 2)
        support = np.zeros((26, 30), bool)
        support[7:19, 9:21] = True
        inspect = frame.fit(self.train, self.part, support)
        mask = inspect(self.train[0])
        self.assertTrue(mask[80, 80])
        self.assertFalse(mask[80, 56])
        self.assertIsNone(inspect(np.full_like(self.train[0], 100)))

    def test_component_alignment_excludes_moving_parts(self):
        image = self.train[0].copy()
        image[62:76, 65:87] = 0
        reference = deviation.scene_reference(self.train)
        score, mask = deviation.outside(
            image, reference, [self.part], [(None, (80, 80))]
        )
        self.assertEqual(score, 0)
        self.assertIsNone(mask)
        model = deviation.learn(self.train, self.labels, self.part)
        z = deviation.residual(image, 0, [(None, (80, 80))], [self.part], [model])
        self.assertGreater(z[68, 74], 6)
        self.assertEqual(z[20, 20], 0)

    def test_neighborhood_ignores_hidden_pixels(self):
        mask = np.ones((25, 25), bool)
        mask[10:15, 10:15] = False
        diff = np.full((25, 25, 3), 7, "f")
        diff[~mask] = 100
        np.testing.assert_allclose(blend.surroundings(diff, mask, (9, 9)), 7, atol=1e-5)

    def test_blending_preserves_rng_and_repeats(self):
        x = np.random.default_rng(42).normal(size=(200, 15)).astype("f")
        state = torch.get_rng_state()
        a = blend.learn(x, 7)
        b = blend.learn(x, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_relation_warning_precedes_local_deviation(self):
        im = self.train[0]
        region = np.ones(im.shape[:2], bool)
        local = np.zeros_like(region)
        local[10, 12] = True
        _, _, first, second = variants.options(
            im,
            (0, 0),
            [(np.array([0.95]), (80, 80))],
            [self.part],
            [([0, 1, 0], np.zeros((26, 30), bool))],
            0,
            region,
            im[None].astype("f"),
            0,
            0,
            deviation=lambda *args: local,
        )
        self.assertTrue(first[20, 20])
        np.testing.assert_array_equal(second, local)
