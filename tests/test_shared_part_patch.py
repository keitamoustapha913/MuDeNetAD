import unittest

import numpy as np

from normal_parts.shared_part_patch import SIZE, crops, desc, detect, render, scores


class PatchTests(unittest.TestCase):
    def test_constant_surface_has_position_and_minimal_variation(self):
        image = np.full((SIZE, SIZE, 3), 120, "B")
        x = desc([image]).reshape(SIZE, SIZE, 8)
        np.testing.assert_allclose(x[:, :, :3], 120 / 255, atol=1e-6)
        self.assertLess(x[:, :, 3:6].max(), 0.001)
        np.testing.assert_allclose(x[9, 15, 6:], [15 / SIZE, 9 / SIZE])

    def test_alarm_keeps_only_connected_pixels(self):
        z = np.zeros((2, 12, 12), "f")
        z[:, 1:4, 1:4] = 0.5
        z[:, 6:8, 6:8] = 0.5
        z[0, 2, 2] = 3
        z[1, 2, 2] = 2
        m = detect(z, 2)
        self.assertEqual(m.sum(), 9)
        self.assertTrue(m[0, 1:4, 1:4].all())

    def test_equal_limit_is_normal(self):
        self.assertFalse(detect(np.ones((1, 5, 5)), 1).any())

    def test_recover_position_after_alignment(self):
        image = np.zeros((180, 260, 3), "B")
        x = np.zeros((90, 130), "B")
        x[20:70, 15:50] = 1
        x[20:70, 80:115] = 1
        image[:, :, 0] = np.arange(260, dtype="B")
        views = crops(image, x, lambda im: x, 5, np.array([1.0, 0.0]))
        self.assertEqual(len(views), 2)
        self.assertLess(views[0][0][24, 1, 0], views[0][0][24, -2, 0])
        self.assertGreater(views[1][0][24, 1, 0], views[1][0][24, -2, 0])
        mask = render(image.shape[:2], views, np.ones((2, SIZE, SIZE), bool))
        self.assertTrue(mask[90, 65] and mask[90, 195])
        self.assertFalse(mask[90, 130])

    def test_skip_missing_pair(self):
        x = np.zeros((80, 80), "B")
        self.assertEqual(crops(None, x, lambda im: x, 5, np.array([1.0, 0.0])), [])

    def test_scoring_limits_batch_size(self):
        a = np.zeros((35, SIZE, SIZE, 3), "B")
        a[:] = np.arange(35)[:, None, None, None]
        calls = []

        def predict(data):
            calls.append(len(data))
            return data[:, :, 0].reshape(-1, SIZE, SIZE)

        raw, light = scores(a, predict)
        self.assertEqual(calls, [16, 16, 3])
        np.testing.assert_allclose(raw[:, 0, 0], np.arange(35) / 255, atol=1e-6)
        np.testing.assert_array_equal(light[:, 0, 0], np.arange(35))
