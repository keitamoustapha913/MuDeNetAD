import unittest

import numpy as np
import torch

from normal_parts import site_length_masks as masks


class LengthMasksTest(unittest.TestCase):
    def setUp(self):
        image = np.zeros((99, 131), np.uint8)
        image[5:13, 10:42] = 180
        image[20:77, 90:98] = 190
        self.image = image

    def test_discovers_pair_and_assigns_lengths_independent_of_angle(self):
        params = masks.find_modes([self.image] * 20)
        self.assertEqual(params[0], 1)
        labels = masks.label(self.image, *params[1:])
        self.assertEqual(labels[8, 25], 1)
        self.assertEqual(labels[45, 94], 2)
        self.assertEqual(labels[45, 45], 0)
        np.testing.assert_array_equal(
            masks.label(self.image.T.copy(), *params[1:]), labels.T
        )

    def test_ambiguous_pairs_are_excluded(self):
        image = self.image.copy()
        image[40:48, 10:42] = 255
        self.assertIsNone(masks.label(image, 100, [31, 56]))
        self.assertEqual(masks.find_modes([np.zeros_like(image)] * 10)[0], 0)

    def test_unpadded_prediction_matches_input_size(self):
        with torch.random.fork_rng(devices=[]):
            train = [self.image] * 3
            data = masks.prep(train, masks.find_modes(train))
            net = masks.train_full(train, data, 42, steps=1)
            fields = masks.predict(net, train)
        self.assertEqual(fields.shape, (3, 2, 99, 131))
        self.assertTrue(np.all(fields.sum(1) <= 1))

    def test_small_separate_parts_do_not_trigger_whole_region(self):
        valid = np.zeros((1, 2, 8, 8), dtype="f")
        valid[0, 0, :2] = 1
        valid[0, 1, -2:] = 1
        test = valid.repeat(3, 0)
        test[1, 1] = 0
        test[2, :, :, 4:] = 0
        region = np.ones((16, 16), bool)
        normal, missing, two = list(masks.alarms(valid, test, region))
        self.assertFalse(any(m.any() for m in normal))
        self.assertTrue(missing[-1].all())
        self.assertTrue(two[1].all())
        self.assertEqual(two[-1].sum(), 64)
        base = np.zeros((3, 16, 16), bool)
        base[1, 2, 2] = True
        counts = masks.compare(base, region, valid, test, [None] * 3)
        self.assertTrue((counts[1, :, 0] == 1).all())

    def test_direct_control_preserves_the_two_sizes(self):
        fields = masks.direct([self.image], (1, 100, [31, 56]))
        self.assertEqual(fields.shape, (1, 2, 99, 131))
        np.testing.assert_array_equal(fields[0, :, 8, 25], [1, 0])
        np.testing.assert_array_equal(fields[0, :, 45, 94], [0, 1])
