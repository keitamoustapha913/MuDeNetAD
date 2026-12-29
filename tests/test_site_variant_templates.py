import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts import site_variant_templates as variants


class VariantTemplatesTest(unittest.TestCase):
    def test_intersection_rescales_to_image_not_batch(self):
        images = np.zeros((4, 12, 24, 3), "B")
        images[2:] = 1

        def regions(image):
            m = np.zeros((6, 8), "B")
            m[2:5, 3:6] = 1
            if image[0, 0, 0]:
                m[0, 1] = 1
            return None, m, [1]

        group = SimpleNamespace(regions=regions, low=1)
        self.assertEqual(
            variants.common_boxes(group, images, np.array([0, 0, 1, 1])), [(9, 4, 9, 6)]
        )

    def test_scene_votes_ignore_hidden_part(self):
        im = np.zeros((8, 8, 3), "B")
        avg = np.stack([im, im + 100]).astype("f")
        stable = np.ones((8, 8), bool)
        stable[:7] = False
        before = variants.evidence(im, avg, stable)
        im[:7] = 100
        np.testing.assert_array_equal(before, variants.evidence(im, avg, stable))

    def test_conflict_requires_an_informative_part(self):
        im = np.zeros((50, 50, 3), "B")
        avg = im[None].astype("f")
        region = np.ones(im.shape[:2], bool)
        part = SimpleNamespace(
            anchor=np.array([25, 25]),
            half=(4, 4),
            box=(20, 20, 10, 10),
            displacement=np.array([2, 2]),
            floor=0.8,
        )

        def run(context):
            return variants.options(
                im,
                (0, 0),
                [(np.array([0.9]), (25, 25))],
                [part],
                [context],
                0,
                region,
                avg,
                0,
                0,
            )

        self.assertFalse(np.any(run(None)))
        local = np.zeros((8, 8), bool)
        local[4, 4] = True
        off, direct, first, second = run(([1, 0, 1], local))
        self.assertFalse(off.any() or first.any())
        self.assertTrue(direct[25, 25] and direct[1, 1])
        self.assertFalse(direct[24, 24])
        np.testing.assert_array_equal(direct, second)

    def test_training_preserves_rng_and_learns_permuted_classes(self):
        x = np.tile(np.eye(3), (8, 1))
        labels = np.tile([1, 2, 0], 8)
        state = torch.random.get_rng_state()
        net = variants.fit(x, labels, 7, steps=80)
        torch.testing.assert_close(state, torch.random.get_rng_state())
        np.testing.assert_array_equal(variants.predict(net, x), labels)

    def test_surface_area_cutoff(self):
        im = np.ones((25, 25, 3), "B") * 90
        avg = np.zeros((1, *im.shape), "f")

        def detect(limit):
            return variants.options(
                im, (0, 0), [], [], [], 0, np.ones((25, 25), bool), avg, 5, limit
            )[0]

        self.assertFalse(detect(625).any())
        self.assertTrue(detect(624).all())
