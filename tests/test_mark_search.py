import unittest

import numpy as np
import torch

from normal_parts.mark_search import edits, ranked, rankfit, samples
from normal_parts.mark_search_check import compare, counts
from normal_parts.material_marks import scan


class MarkSearchTests(unittest.TestCase):
    def test_brightness_recovers_achromatic_trough(self):
        image = np.full((80, 80, 3), 180, "B")
        image[20:60, 38:43] = 45
        area = np.ones(image.shape[:2], bool)
        self.assertEqual(scan(image, area, 2, 0), [])
        hits = scan(image, area, 2, 0, brightness=True)
        self.assertTrue(any(38 <= x <= 42 for (x, _, _), _ in hits))

    def test_labels_are_from_edited_pixels(self):
        image = np.full((80, 80, 3), 180, "B")
        mask = np.zeros(image.shape[:2], "B")
        mask[20:60, 38:43] = 1
        paint = image.copy()
        paint[mask > 0] = 45
        bank = list(
            samples((np.ones_like(mask, bool), 2, 0), edits([image], [(paint, mask)]))
        )
        self.assertTrue(any(label for _, label in bank))
        self.assertTrue(np.all(image == 180))

    def test_rank_preserves_ties_and_does_not_consult_truth(self):
        net = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        hits = [
            ((i, 1, 0), np.full((33, 21, 3), v, "B"))
            for i, v in enumerate([20, 80, 80])
        ]
        self.assertEqual([f[0] for f, _ in ranked(net, hits)], [1, 2, 0])
        truth = np.zeros((3, 3), bool)
        truth[1, 1] = True
        report = compare([hits, []], truth, {"42": net})
        self.assertEqual(report["color"], [0, 1, 1, 1])
        self.assertEqual(report["42"], [1] * 4)
        self.assertEqual(report["color_42"], report["42"])
        self.assertEqual(counts([], truth), [0] * 4)

    def test_no_positive_examples(self):
        self.assertIsNone(rankfit([], [], 42))
        state = torch.get_rng_state()
        self.assertIsNone(rankfit([np.zeros((33, 21, 3), "B")], [0], 42))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
