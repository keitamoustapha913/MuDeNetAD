import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts import shared_patch_remainder as rem
from normal_parts.shared_patch_family import alarms, classify, descriptors, run


class FamilyTests(unittest.TestCase):
    def test_discovers_multiple_quantities_and_ignores_rare_sizes(self):
        rows = [[(v, None, None) for v in [11, 11, 19, 32]] for _ in range(7)]
        rows[0].append((46, None, None))
        self.assertEqual(rem.discover(rows, 7), [(11, 2), (19, 1), (32, 1)])
        self.assertEqual(rem.discover([[], rows[0]], 7), [])

    def test_residual_leaves_input_unchanged(self):
        x = np.ones((2, 12, 16), "f")
        area = np.ones((12, 16), "B")
        area[:, 0] = 0
        delta = rem.residual(
            x, area, np.array([[[3, 5]], [[4, 9]]]), 5, np.zeros_like(area)
        )
        self.assertFalse(delta[:, :, 0].any())
        self.assertEqual(delta[0, 3, 5], 0)
        self.assertEqual(delta[1, 3, 5], 1)
        self.assertTrue(x.all())

    def test_missing_proposals_use_background(self):
        frames = np.ones((2, 8, 8), "f")
        mask = frames[0] > 0
        crop = np.eye(2, 3, dtype="f")
        scan = ([(5, 2)], [frames[0]], frames, 30, [[(1, 0, crop, mask)], []])
        x, y = descriptors(scan)
        self.assertEqual(y.tolist(), [[0, 1, 1], [1, 1, 1]])
        self.assertEqual(float(x[1].sum()), 0)

    def test_classifier_cannot_learn_from_later_photos(self):
        x = torch.rand(6, 3, 3, 7, generator=torch.Generator().manual_seed(7))
        y = torch.tensor([[0, 1, 2]] * 6)
        for joint in (False, True):
            a = classify(x, y, [(6, 1), (9, 1)], 4, 42, joint)
            b = classify(x[:4], y[:4], [(6, 1), (9, 1)], 4, 42, joint)
            torch.testing.assert_close(a[:4], b)

    def test_inventory_distinguishes_replacement_and_shortage(self):
        prob = torch.nn.functional.one_hot(
            torch.tensor([[0, 1, 2], [0, 0, 2], [0, 2, 2], [0, 1, 1]]), 3
        ).float()
        low, high, conflict, _ = alarms(prob, [(4, 1), (9, 1)], 1)
        self.assertEqual(low.tolist(), [False, False, True, False])
        self.assertEqual(high.tolist(), [False, False, False, True])
        self.assertEqual(conflict.tolist(), [False, True, False, True])

    def test_duplicate_roots_invalid(self):
        with self.assertRaises(ValueError):
            next(run([Path(".")] * 5))

    def test_scanning_a_rotated_copy_retains_its_location(self):
        pattern = np.zeros((7, 13), dtype="f")
        pattern[2:5, 1:11] = 0.65
        pattern[1:6, 10:12] = 1
        frame = np.zeros((48, 64), dtype="f")
        frame[10:23, 30:37] = np.rot90(pattern)
        found = rem.proposals(frame, [pattern], 1)
        self.assertTrue(found)
        self.assertGreater(found[0][0], 0.95)
        self.assertTrue(found[0][3][15, 33])

    def test_replayed_counts_and_prior_match_the_center_study(self):
        root = Path(__file__).resolve().parents[1]
        previous = [
            r.split()
            for r in (root / "shared_patch_center_results.txt").read_text().splitlines()
        ]
        prior = {
            (r[0], r[1]): r[11:18]
            for r in previous
            if r[2] == "shared" and r[6] == "rerank"
        }
        current = [
            r.split()
            for r in (root / "shared_patch_family_results.txt").read_text().splitlines()
        ]
        self.assertEqual(len(current), 36)
        checked = set()
        for row in current:
            if row[2:4] == ["joint", "prior"]:
                key = tuple(row[:2])
                self.assertEqual(row[4:], prior[key])
                checked.add(key)
        self.assertEqual(checked, set(prior))
