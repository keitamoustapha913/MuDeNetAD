import unittest

import numpy as np

from normal_parts.mobile_residue import MobileResidue, choose, proposals
from normal_parts.mobile_residue_results import replay


class ResidueTests(unittest.TestCase):
    def test_only_unexplained_edges_remain(self):
        empty = np.zeros((80, 80), bool)
        part = empty.copy()
        part[10:30, 10:30] = True
        grad = part.astype(float) * 25
        grad[55:65, 55:65] = 25
        for neural, compact in [(part, empty), (empty, part)]:
            score, mask = proposals(~empty, grad, neural, empty, compact)["net"]
            self.assertEqual(score, 100)
            self.assertFalse(mask[part].any())
            self.assertTrue(mask[60, 60])

    def test_no_evidence_outside_region(self):
        blank = np.zeros((32, 32), bool)
        for score, mask in proposals(
            blank, np.full(blank.shape, 30.0), ~blank, blank, blank
        ).values():
            self.assertEqual(score, 0)
            self.assertFalse(mask.any())

    def test_preserve_prior_and_ignore_projection_only(self):
        self.assertIsNone(choose({"net": 12}, 5))
        self.assertIsNone(choose({"local": 12}, 0))
        self.assertEqual(choose({"net": 12}, 0), "net")

    def test_strict_calibration(self):
        model = MobileResidue()
        model.responses = lambda score: {"net": (score, np.ones((4, 4), bool))}
        model.calibrate([4, 8, 2])
        self.assertFalse(model.options(8))
        self.assertTrue(model.predict(9, np.zeros((4, 4), bool)).all())

    def test_replay_does_not_choose_using_overlap(self):
        rows = {"bag": {"a": [10, 0, 0]}}
        data = {"bag": {"images": {"a": [10, {"net": [0, 8], "local": [10, 10]}]}}}
        self.assertEqual(replay(rows, data, "full")["bag"]["a"], [10, 0, 8])
        self.assertEqual(rows["bag"]["a"], [10, 0, 0])
