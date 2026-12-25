import unittest

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from normal_parts.patch_search import PatchSearch, recurring_groups, symmetric


def scenes(k, seed, shape):
    rng = np.random.default_rng(seed)
    ims = []
    targets = []
    for j in range(52):
        im = rng.normal(80, 10, (128, 192)).clip(0, 255).astype("uint8")
        coords = []
        while len(coords) < k:
            p = rng.integers([15, 15], [177, 113])
            if not coords or cdist([p], coords).min() > 30:
                coords.append(p)
        for p in coords:
            a = int(rng.integers(165, 245))
            if shape == "plus":
                cv.drawMarker(im, tuple(p), a, cv.MARKER_CROSS, 15, 3)
            elif shape == "x":
                cv.drawMarker(im, tuple(p), a, cv.MARKER_TILTED_CROSS, 13, 3)
            else:
                cv.rectangle(im, p - 5, p + 5, a, 2)
        ims.append(cv.cvtColor(im, cv.COLOR_GRAY2BGR))
        targets.append(coords)
    return np.stack(ims), np.stack(targets)


class PatchSearchTests(unittest.TestCase):
    def test_symmetry_preserves_unrelated_channels(self):
        a = np.random.default_rng(42).normal(size=(3, 7, 7))
        pooled = symmetric(a)
        np.testing.assert_allclose(symmetric(a[:, :, ::-1]), pooled)
        np.testing.assert_allclose(symmetric(a.transpose(0, 2, 1)), pooled)
        np.testing.assert_allclose(symmetric(pooled), pooled)

    def test_moving_points_are_not_one_rigid_group(self):
        pts = np.random.default_rng(1).uniform(0, 200, (60, 4, 2))
        self.assertIsNone(recurring_groups(pts))

    def test_no_pattern_in_constant_images(self):
        self.assertIsNone(PatchSearch.learn(np.zeros((40, 64, 96, 3), np.uint8)))

    def test_finds_whole_parts_on_unseen_positions(self):
        for k, shape in [(3, "plus"), (5, "x"), (6, "square")]:
            with self.subTest(shape=shape):
                images, points = scenes(k, 13, shape)
                model = PatchSearch.learn(images[:40])
                self.assertIsNotNone(model)
                self.assertEqual(model.count, k)
                for im, targets in zip(images[40:], points[40:], strict=True):
                    distances = cdist(targets, model.locate(im)[:-1, :2])
                    self.assertLessEqual(
                        distances[linear_sum_assignment(distances)].max(), 2
                    )
