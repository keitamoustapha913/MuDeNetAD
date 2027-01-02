import unittest
from pathlib import Path

import numpy as np

from normal_parts.shared_patch_anchor import (
    align,
    detect,
    examples,
    filters,
    locate,
    replace,
    shortage,
)


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.short = np.zeros((7, 21), "f")
        self.short[2:5, 6:15] = 0.5
        self.short[:, 6] = 1
        self.long = np.zeros_like(self.short)
        self.long[2:5, 2:19] = 0.5
        self.long[:, 2] = 1
        self.modes = [(8, 1), (16, 1)]

    def test_alignment_is_independent_of_direction(self):
        np.testing.assert_array_equal(align(self.short), align(self.short[:, ::-1]))
        self.assertEqual(align(self.short).mean(0).argmax(), 3)

    def test_replacement_extends_and_trims_from_the_same_landmark(self):
        pats = [self.short, self.long]
        identity = np.eye(2, 3, dtype="f")
        extra = replace(pats, self.modes, 0, 1, identity, (7, 32))
        moved = identity.copy()
        moved[0, 2] = -4
        trim = replace(pats, self.modes, 1, 0, moved, (7, 32))
        np.testing.assert_array_equal(extra, trim)
        self.assertEqual(np.where(extra[3])[0].tolist(), list(range(15, 23)))
        self.assertFalse(replace(pats, self.modes, 0, 0, identity, (7, 32)).any())

    def test_template_scan_and_inverse_map(self):
        frames = np.zeros((1, 30, 40), "f")
        frames[0, 10:17, 5:26] = self.short
        peaks = locate(frames, filters([self.short], 4), 1)
        np.testing.assert_array_equal(peaks[0, 0, 1:3], [11, 13])
        m = np.float32([[1, 0, -5], [0, 1, -10]])
        xy = examples([self.short], [[(1, 0, m, None)]], 1)
        np.testing.assert_array_equal(xy[0, 0], [11, 13])

    def test_neural_training_excludes_later_frames(self):
        m = np.float32([[1, 0, -5], [0, 1, -10]])
        frames = np.zeros((4, 30, 40), "f")
        frames[:, 10:17, 5:26] = self.short
        rows = [[(1, 0, m, None)]] * 4
        scan = ([(8, 1)], [self.short], frames, 0, rows)
        a = detect(scan, 3, 7, steps=4)
        frames[3] = 1
        rows[-1] = []
        b = detect(scan, 3, 7, steps=4)
        np.testing.assert_array_equal(a[:3], b[:3])

    def test_shortage_calibrates_on_healthy_prefix_only(self):
        mass = np.array([0.9, 1.1, 0.8, 0.7, 0.1])
        peaks = np.ones((5, 2, 3))
        self.assertEqual(
            shortage(mass, peaks, 2, 2, 3).tolist(), [False, False, False, True, True]
        )

    def test_replays_size_conflict_control(self):
        root = Path(__file__).resolve().parents[1]
        previous = [
            r.split()
            for r in (root / "shared_patch_family_results.txt").read_text().splitlines()
        ]
        expected = {
            tuple(r[:2]): r[4:] for r in previous if r[2:4] == ["joint", "amount_mix"]
        }
        current = [
            r.split()
            for r in (root / "shared_patch_anchor_results.txt").read_text().splitlines()
        ]
        self.assertEqual(len(current), 32)
        self.assertEqual(
            {tuple(r[:2]): r[4:] for r in current if r[2:4] == ["material", "whole"]},
            expected,
        )
