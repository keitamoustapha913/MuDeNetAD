import unittest

import numpy as np
import torch

from normal_parts import shared_lengths as lengths


class LengthTests(unittest.TestCase):
    def test_modes_count_each_photo_once(self):
        rows = [[(80,), (135,)] for _ in range(12)]
        rows[0] += [(255,)] * 40
        sizes = lengths.modes(rows)
        self.assertEqual(len(sizes), 2)
        self.assertEqual([j for j, _ in lengths.members(rows[0], sizes)], [0, 1])
        self.assertEqual(lengths.modes([[], []]), [])

    def test_wide_end_anchors_direction(self):
        image = np.zeros((80, 140), "B")
        image[35:45, 25:115] = 1
        image[28:52, 15:33] = 1
        for k in range(4):
            view = np.rot90(image, k)
            (row,) = lengths.proposals(view)
            self.assertAlmostEqual(row[0], 99, places=3)
            patch = lengths.align(view, row, 99, 26)
            self.assertGreater(patch[:, 30].sum(), patch[:, 102].sum())

    def test_only_disputed_segment(self):
        row = (50, 12, np.array([15.0, 12.0]), np.array([1.0, 0.0]))
        args = ((60, 100), [row], [30, 50], 4, [(1, 0, 0)])
        difference = lengths.paint(*args)
        whole = lengths.paint(*args, whole=True)
        self.assertTrue(difference[12, 50])
        self.assertFalse(difference[12, 25])
        self.assertTrue(whole[12, 25])
        self.assertTrue((difference <= whole).all())

    def test_classifier_and_random_state(self):
        patches = []
        for size in (20, 40):
            patch = np.zeros((24, 52), "B")
            patch[9:15, 5 : 5 + size] = 255
            patches.append(patch)
        state = torch.random.get_rng_state()
        model = lengths.train(patches, [0, 1], 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(model(lengths.features(patches)).argmax(1).tolist(), [0, 1])
        self.assertIsNone(lengths.Lengths.learn(None, None, [], [], 42))
