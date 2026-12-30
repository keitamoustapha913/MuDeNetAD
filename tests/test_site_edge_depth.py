import unittest

import numpy as np
import torch

from normal_parts import site_edge_depth as depth


class EdgeDepthTests(unittest.TestCase):
    def setUp(self):
        self.clean = np.zeros((320, 400, 3), "B")
        self.clean[30:-30, 30:-30] = 100
        self.cut = self.clean.copy()
        self.cut[30:49, 150:250] = 0

    def test_rotate_back_to_input_frame(self):
        for rotation in range(4):
            image = np.rot90(self.cut, rotation).copy()
            row = depth.profiles(image)
            pred = depth.bank([row])[0]
            score = depth.strongest(pred, row)[0]
            shape = image.shape[:2]
            self.assertIsNone(depth.outline(shape, row, pred, score))
            mask = depth.outline(shape, row, pred, 5)
            restored = np.rot90(mask, -rotation)
            self.assertTrue(restored[39, 200])
            self.assertFalse(restored[100:].any())
            self.assertFalse(restored[:, :130].any())

    def test_no_replacement_or_missing_frame(self):
        self.assertEqual(depth.predict(object(), self.cut, 1), (None, None))
        blank = np.zeros_like(self.clean)
        self.assertIsNone(depth.profiles(blank))
        self.assertIsNone(depth.learn([blank] * 8, [], 42))
        self.assertEqual(depth.predict(None, self.cut, 0), (None, None))

    def test_trained_depth_and_normal_limit(self):
        before = torch.random.get_rng_state()
        model = depth.learn([self.clean] * 8, [self.clean], 7)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(depth.predict(model, self.clean, 0), (None, None))
        raw, learned = depth.predict(model, self.cut, 0)
        self.assertTrue(raw[40, 200] and learned[40, 200])

    def test_width_tracks_connected_half_height_not_remote_peaks(self):
        a = np.array([4, 0, 3, 5, 3, 0, 0])
        b = np.array([0, 4, 4, 5, 4, 4, 0])
        self.assertEqual(depth.edge_span([[(None, None, a), (None, None, b)]]), 4)
        self.assertEqual(depth.edge_span([[(None, None, np.zeros(7))]]), 1)
