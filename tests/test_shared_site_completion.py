import unittest

import numpy as np
import torch

from normal_parts.shared_site_completion import (
    aligned,
    contrast,
    fit,
    masks,
    project,
    visible,
)


class SiteCompletionTest(unittest.TestCase):
    def test_alignment_is_invertible(self):
        im = np.zeros((80, 80, 3), "B")
        im[14:54, 24:32, 2] = 255
        body, _, matrix = next(aligned(im, 90, 64))
        y, x = np.where(body > 0.5)
        self.assertGreater(np.ptp(x), np.ptp(y))
        np.testing.assert_allclose(matrix @ [31.5, 31.5, 1], [27.5, 33.5])
        np.testing.assert_allclose(matrix[:, :2].T @ matrix[:, :2], np.eye(2))

    def test_empty_and_uniform(self):
        self.assertFalse(visible(np.full((32, 32), 30, "B")).any())
        self.assertEqual(masks(None, []), {})
        with self.assertRaises(ValueError):
            fit([(np.ones((32, 32), "f"), np.ones((32, 32), "B"), None)], 7, steps=1)

    def test_training_repeat_and_symmetric_support(self):
        body = np.zeros((32, 32), "f")
        body[12:20, 10:22] = 1
        gray = np.zeros_like(body, dtype="B")
        gray[15:17, 25:31] = 255
        data = [(body, gray, np.eye(2, 3))] * 3
        net, region, mean = fit(data, 42, steps=2)
        np.testing.assert_array_equal(region, region[::-1, ::-1])
        self.assertFalse(region[body > 0].any())
        np.testing.assert_allclose(mean, 0.5)
        again = fit(data, 42, steps=2)[0]
        for x, y in zip(net.parameters(), again.parameters(), strict=True):
            torch.testing.assert_close(x, y)
        results = masks((net, region, mean), data)
        self.assertEqual(results["mean_half"][0], 0)
        self.assertGreater(results["mean1"][0], 0)

    def test_project_ignores_present_pixels_and_selects_highest_score(self):
        region = np.zeros((12, 12), bool)
        region[2, 2] = region[9, 9] = True
        items = [(None, None, i) for i in range(2)]
        near = np.array([[False, True], [True, False]])
        score, mask, index = project(
            region, items, near, np.ones((2, 2)), np.array([0.1, 0.9])
        )
        self.assertEqual((score, index), (0.9, 1))
        self.assertEqual(mask.sum(), 9)
        self.assertTrue(mask[9, 9])

    def test_contrast_tolerates_brightness_and_reversal(self):
        region = np.zeros((24, 24), bool)
        region[10:14, 2:7] = region[10:14, -7:-2] = True
        gray = np.full((24, 24), 30, "B")
        bright = gray.copy()
        bright[11, 2:7] += 70
        items = [(None, g, None) for g in (gray, bright, bright[::-1, ::-1] + 20)]
        np.testing.assert_array_equal(contrast(region, items), [0, 70, 70])
