import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.mobile_break import crops, erase, review, search
from normal_parts.mobile_break_results import delta


class BreakReviewTest(unittest.TestCase):
    def test_erase_targets_material_only(self):
        full = torch.ones(8, 33, 33)
        bg = torch.zeros_like(full)
        edited, mask = erase(full, bg)
        self.assertTrue(mask.any())
        torch.testing.assert_close(mask, edited == 0)
        self.assertFalse(erase(bg, full)[1].any())

    def test_crop_with_border(self):
        image = np.arange(80, dtype="B").reshape(1, 8, 10)
        values = crops(image, np.array([[[0, 0], [9, 7]]]))
        self.assertEqual(values[0, 0, 0, 0], -1)
        self.assertEqual(values[0, 1, -1, -1], 79 / 128 - 1)

    def test_search_rejects_intact_center_after_rotation(self):
        def net(x):
            return x[:, :, 16:-16:4, 16:-16:4]

        images = np.zeros((10, 63, 71), "B")
        images[:, 24, 26] = 255
        images[:, 36, 46] = 180
        known = [np.array([[26, 24]])] * 9 + [np.empty((0, 2))]
        found = search(net, images, known, 6)
        np.testing.assert_array_equal(found[:, :2], [[46, 36]] * 9 + [[26, 24]])

    @patch("normal_parts.mobile_break.decode")
    @patch("normal_parts.mobile_break.search")
    def test_one_missing_only_and_strict_threshold(self, scan, decode):
        images = np.zeros((4, 48, 48), "B")
        pts = np.zeros((4, 3, 3))
        pts[:, :, 2] = [[0, 0, 0], [1, 1, 1], [1, 1, 0], [1, 1, 0]]
        scan.return_value = np.array([[20, 20, 1], [20, 20, 2]])
        decode.return_value = np.full((2, 33, 33), 0.4, "f")
        out = review((None, None, 1), images, pts, (1, 1, 1, 6, 3), 0.5, (48, 48))
        self.assertEqual(list(out), [3])
        self.assertFalse(out[3][1][1].any())
        self.assertTrue(out[3][1][2].any())

    def test_replay_preserves_controls_and_threshold_order(self):
        prior = {"p": {"fit": {}, "images": {"i": [9, [[7, 11], [7, 11], [0, 0]]]}}}
        options = [[5, 8], [4, 5], [6, 9]]
        edit = {"limit": 1, "changes": {"i": [2, options]}}
        current = {"p": {**prior["p"], "breaks": edit}}
        self.assertEqual(delta(current, prior), {"p": edit})
        options[2] = [6, 6]
        with self.assertRaises(ValueError):
            delta(current, prior)
