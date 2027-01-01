import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import shared_roaming as roam


def patterns(n, fixed=False):
    rng = np.random.default_rng(42)
    out = []
    for j in range(20):
        im = rng.integers(10, 25, (110, 160), dtype="B")
        for i in range(n):
            x = 20 + i * 32
            y = 50 if fixed else int(rng.integers(15, 95))
            cv.rectangle(im, (x - 4, y - 4), (x + 4, y + 4), 220, -1)
            cv.rectangle(im, (x - 2, y - 2), (x + 2, y + 2), 40, -1)
        out.append(im)
    return out


class RoamingTest(unittest.TestCase):
    def test_discovers_counts_without_fixed_coordinates(self):
        for count in (2, 3, 4):
            gap, _, n = roam.pick(patterns(count))
            self.assertGreater(gap, 0.1)
            self.assertEqual(n, count)
        self.assertLess(roam.pick(patterns(3, True))[0], 0.1)

    def test_dense_scores_match_patch_network(self):
        ims = patterns(2)
        _, t, n = roam.pick(ims)
        state = torch.random.get_rng_state()
        net = roam.train_detector(ims, t, n, 7, rounds=0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        scores, coords = roam.dense(net, ims[:2], t)
        patches = roam.crops(ims[:2], coords, len(t) // 2)
        expected = net(patches.flatten(0, 1)).detach().numpy().reshape(scores.shape)
        np.testing.assert_allclose(scores, expected, atol=0.0001)

    def test_cutoff_and_extent(self):
        im = patterns(3)[0]
        image = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
        t = im[45:54, 15:24].copy()
        floor = float(roam.peak(im, t)[0][2])
        area = np.zeros_like(im)
        area[20:55, 30:70] = 1
        model = roam.Moving(t, 3, None, floor, area)
        self.assertFalse(model.predict(image).any())
        model.floor += 0.01
        np.testing.assert_array_equal(model.predict(image), area > 0)
        self.assertIsNone(roam.Moving.learn([], [], 7))
