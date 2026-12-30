import unittest

import numpy as np

from normal_parts.mobile_spectrum import discover, evidence, target, texture
from normal_parts.mobile_spectrum_results import extend


class MobileSpectrum(unittest.TestCase):
    def test_learn_lengths_and_align_training_grid(self):
        im = np.zeros((90, 125), "B")
        im[8:21, 10:65] = 180
        im[40:53, 20:103] = 180
        spec = (0.8, 1, 90, 6, 4, 30.0)
        level, modes, pairs = discover(np.stack([im] * 12), spec)
        self.assertEqual(modes, [54, 82])
        self.assertEqual(level, 100)
        self.assertEqual(len(pairs), 12)
        labels = target(pairs[0], im.shape, 6)
        self.assertEqual(labels.shape, texture(im.repeat(2, 0).repeat(2, 1)).shape[:2])
        im[40:53] = 0
        self.assertIsNone(discover(np.stack([im] * 12), spec))

    def test_missing_line_evidence_is_rotation_invariant(self):
        m = np.zeros((38, 38), "f")
        m[4:7, 9:25] = 5
        self.assertEqual(evidence(m, 82, 6), [48, 0])
        m[19:22, 9:25] = 5
        self.assertEqual(evidence(m, 82, 6), [96, 48])
        self.assertEqual(evidence(m.T, 82, 6), [96, 48])

    def test_boundary_and_shortage_controls(self):
        base = {
            "local": (10, [[4, 8]]),
            "broad": (10, [[6, 60]]),
            "blank": (10, [[0, 0]]),
        }
        data = {
            "lengths": [54, 82],
            "minimum": [60, 12],
            "examples": 15,
            "margins": [[0, 0], [0, 0]],
            "images": {k: [[45, 2], [10, 9, 90]] for k in base},
        }
        rows = extend(base, data)
        self.assertEqual(rows["local"][1][-1], [4, 8])
        self.assertEqual(rows["broad"][1][1], [9, 90])
        self.assertEqual(rows["broad"][1][-2], [6, 60])
        self.assertEqual(rows["blank"][1][1], [0, 0])
        self.assertEqual(rows["blank"][1][-1], [9, 90])
        data["images"]["blank"][0] = [45, 16]
        self.assertEqual(extend(base, data)["blank"][1][-1], [0, 0])
