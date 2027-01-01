import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_residual_overlap as model


def piece(x, y, angle=0, label=0, score=0.9):
    return score, label, np.array([x, y], dtype=float), angle, None


class OverlapTests(unittest.TestCase):
    def test_overlap_normalized_to_shorter_claim(self):
        lengths = [20, 40]
        a = piece(30, 30)
        b = piece(30, 30, label=1)
        self.assertAlmostEqual(model.separate([a, b], lengths), 0.0)
        self.assertEqual(model.separate([a, piece(60, 30)], lengths), 1.0)
        self.assertAlmostEqual(model.separate([a, piece(40, 30)], lengths), 0.5)
        self.assertAlmostEqual(model.separate([piece(30, 30, 90), b], lengths), 0.7)

    def test_recover_only_corroborated_warnings(self):
        detector = model.Overlap(None, [], [], 0, 42)
        detector.lengths = [20, 40]
        detector.nets["original"] = None
        detector.bounds = {"original": 0.9, "appearance": 0.6, "separate": 0.7}
        a = piece(30, 30)
        with patch.object(model, "confidence", return_value=torch.tensor(0.8)):
            self.assertIn(
                "agreement", detector.accepted([a, piece(70, 30)], None, None)
            )
            self.assertNotIn(
                "agreement", detector.accepted([a, piece(40, 30)], None, None)
            )
            self.assertNotIn(
                "agreement",
                detector.accepted([a, piece(70, 30, score=0.5)], None, None),
            )
        with patch.object(model, "confidence", return_value=torch.tensor(0.95)):
            self.assertIn("agreement", detector.accepted([a, a], None, None))
