import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_set_completion as sets
from normal_parts import site_template_completion as template


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.data = np.random.default_rng(42).standard_normal((40, 4, 3)).astype("f")
        self.image = np.zeros((192, 256, 3), "B")
        for center in [(50, 70), (150, 100)]:
            cv.circle(self.image, center, 7, (210, 210, 210), -1)
        self.group = sets.Group(0, 120, True, 50, 300, 2)

    def test_extract_excludes_border_and_finds_count(self):
        self.image[:30, :30] = 255
        data = self.group.extract(self.image)
        self.assertEqual(data.shape, (2, 9))
        np.testing.assert_array_equal(data[0], data[1])
        self.assertIsNone(self.group.extract(np.zeros_like(self.image)))

    def test_discovered_count_uses_normal_images(self):
        group = sets.discover([self.image] * 13)
        self.assertEqual(group.count, 2)
        self.assertIsNone(sets.discover([np.zeros_like(self.image)]))

    def test_prediction_cannot_read_omitted_member(self):
        model = sets.Memory.learn(self.data)
        x = self.data[:2].copy()
        y, previous = model.inputs(x)
        x[:, 2] += 50
        changed, current = model.inputs(x)
        self.assertFalse(torch.equal(y[:, 2], changed[:, 2]))
        torch.testing.assert_close(previous[:, 2], current[:, 2])

    def test_reordering_moves_prediction_with_member(self):
        model, data = sets.prepare(self.data)
        net = sets.fit([data], 7, steps=4)
        indices = [1, 3, 2, 0]
        a = sets.errors(model, data[0], self.data, [net])
        b = sets.errors(model, data[0], self.data[:, indices], [net])
        np.testing.assert_allclose(a[:, indices], b, atol=1e-5)

    def test_transfer_leaves_target_out(self):
        with patch.object(sets, "fit") as fit:
            sets.transfer({"a": (None, "first"), "b": (None, "second")}, "a", 7)
            fit.assert_called_once_with(["second"], 7)

    def test_count_requires_validation_consistency(self):
        support = np.ones((192, 256), bool)
        for stable in (True, False):
            masks = sets.masks(self.group, self.image, None, support, stable)
            self.assertEqual([m.any() for m in masks], [False] * 3 + [stable] * 2)

    def test_invalid_or_overlapping_spare_rejected(self):
        rows = np.zeros((12, 3, 3))
        rows[:, 1, 2] = 0.7
        rows[:, 2, 2] = 0.4
        self.assertAlmostEqual(template.cutoff(rows), 0.55)
        rows[:, 2, 2] = 0.8
        self.assertIsNone(template.cutoff(rows))
        rows[:, 2, 2] = -2
        self.assertIsNone(template.cutoff(rows))

    def test_consistent_partition_and_failed_validation(self):
        train = np.tile(np.array([[0, 0], [0, 0], [1, 1], [1, 1]], "f"), (40, 1, 1))
        expected, groups = template.partition([train, train, train])
        self.assertEqual(expected, 2)
        self.assertTrue((groups[2].sum(1) == 2).all())
        self.assertIsNone(template.partition([train, np.zeros_like(train), train]))

    def test_template_relocates_parts(self):
        pattern = template.template(self.group, [self.image])
        shifted = np.roll(self.image, 8, axis=1)
        rows = template.locate(shifted, pattern, 2)
        self.assertEqual(set(map(tuple, rows[:2, :2])), {(58, 70), (158, 100)})
