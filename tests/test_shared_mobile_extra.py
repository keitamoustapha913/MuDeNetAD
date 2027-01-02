import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.shared_mobile_extra import (
    Extra,
    match,
    maxima,
    normalize,
    outline,
    targets,
    train,
    views,
)


class ExtraTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((90, 100), "B")
        self.image[20, 20] = 255
        self.image[35, 70] = 240
        self.image[60, 70] = 220
        self.space = SimpleNamespace(radius=6, region=np.ones(self.image.shape, bool))

    def test_peaks_keep_distance_and_respect_boundary(self):
        self.space.region[:, 60:] = False
        p = maxima(self.image, self.space)
        self.assertTrue((p[:, 0] < 60).all())
        self.assertEqual(p[0].tolist(), [20, 20])
        i, j = np.triu_indices(len(p), 1)
        self.assertTrue((np.linalg.norm(p[i] - p[j], axis=1) > 6).all())
        self.assertEqual(views(self.image, p, 6).shape, (len(p), 21, 21))

    def test_no_proposals_outside_region(self):
        self.space.region[:] = False
        extra = Extra(None, self.space, None, None, None, 0, 0)
        self.assertEqual(extra.options(self.image), {})

    def test_require_two_targets(self):
        self.assertIsNone(targets(None, self.image, [], np.array([[1, 2]])))

    def test_normalization_ignores_uniform_shift(self):
        x = np.array([[2, 1, 6], [1, 1, 1]], dtype="f")
        np.testing.assert_allclose(normalize(x), normalize(x + 3))
        self.assertFalse(normalize(x)[1].any())

    def test_matching_direction(self):
        self.image[20, 21:23] = [120, 50]
        grid = np.array([[[0, 0], [1, 0], [2, 0]], [[0, 0], [-1, 0], [-2, 0]]])
        patterns = normalize(np.array([[255, 120, 50], [0, 0, 255]], "f"))
        angles, k, score = match(self.image, np.array([[20, 20]]), patterns, grid)
        self.assertEqual(angles[0], 0)
        self.assertEqual(k[0], 0)
        self.assertAlmostEqual(score[0], 1, places=5)

    def test_only_repeated_type_selected(self):
        args = (
            self.image.shape,
            np.array([[10, 10], [10, 40], [10, 60]]),
            np.zeros(3),
            np.array([0, 1, 0]),
            np.array([22, 38]),
            6,
        )
        result = outline(*args)
        self.assertTrue(result[10, 20] and result[60, 20])
        self.assertFalse(result[40].any())
        self.assertTrue(outline(*args, all_parts=True)[40, 20])

    def test_repeatable_fitting(self):
        crops = np.ones((4, 3, 21, 21), "B")
        labels = [[1, 2]] * 4
        before = torch.get_rng_state()
        a = train(crops, labels, 7, steps=2)
        b = train(crops, labels, 7, steps=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p, q)
