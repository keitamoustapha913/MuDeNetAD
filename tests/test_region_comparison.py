import unittest

import numpy as np
import torch

from region_evidence import compare, evidence
from region_evidence_audit import evaluate


class Net:
    offsets = torch.tensor([[0, 0]])

    def __init__(self, scores):
        self.scores = torch.tensor(scores, dtype=torch.float)

    def score(self, image, peak):
        return 2

    def logit(self, samples, y, x):
        return self.scores[x]


class RegionEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((1, 3, 3), np.uint8)
        self.mask = np.array([[True, True, False]])
        self.net = Net([1, 1, 1.5])

    def choices(self, other):
        return compare(
            [(self.net, 1), (other, 1)], self.image, (0, 2), self.mask, ~self.mask
        )

    def test_strong_small_region_can_win_and_both_votes_required(self):
        self.assertEqual(set(self.choices(self.net)), {"peak", "mean"})
        self.assertEqual(set(self.choices(Net([1, 1, -1]))), {"peak"})
        self.net = Net([1, 1, 3])
        self.assertEqual(set(self.choices(self.net)), {"peak", "mean", "total"})

    def test_area_weights_and_negative_evidence(self):
        mask = np.array([[True, False, True, True, False, False]])
        self.assertEqual(evidence(Net([3, -2, 0]), self.image, mask), (1.5, 1.0))

    def test_overlap_and_empty_are_unchanged(self):
        for other in (self.mask, np.zeros_like(self.mask)):
            self.assertEqual(compare([], self.image, (0, 0), self.mask, other), {})

    def test_rejects_lost_peak_or_changed_counts(self):
        ref = [["p", 42, 3, 1, {"k": [2, 1, 1]}]]
        for choices in ({}, {"k": {"peak": [2, 1, 1], "mean": [2, 0, 1]}}):
            with self.assertRaises(ValueError):
                list(evaluate([["p", 42, choices]], ref, []))
