import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import path_gap as pg
from normal_parts.live_composition_check import gap_rows


class PathGapTest(unittest.TestCase):
    def test_longest_below_floor(self):
        self.assertEqual(pg.interval(np.array([1, 0, 1, 1, 0, 0, 0, 2]), 1), (4, 7))
        self.assertIsNone(pg.interval(np.ones(5), 1))

    def test_extent_requires_two_visible_ends(self):
        y = np.arange(12, dtype=float)
        self.assertIsNone(pg.outline((30, 30), 1, y, (1, 5), 1, 4))
        self.assertIsNone(pg.outline((30, 30), 1, y, (6, 11), 1, 4))
        mask = pg.outline((30, 30), 1, y, (4, 8), 1, 4)
        self.assertEqual(np.flatnonzero(mask.any(0)).tolist(), list(range(8, 20)))
        self.assertLess(np.where(mask[:, 8])[0].mean(), np.where(mask[:, 19])[0].mean())

    def test_orientation_and_raw_evidence(self):
        im = np.zeros((80, 40, 3), "B")
        gap = pg.Gap(None, 1, 4, 0, 3)
        logits = torch.full((20, 40), -10.0)
        logits[10, :] = 10
        logits[10, 12:18] = -10
        with (
            patch.object(pg.student, "crop", return_value=(0, np.rot90(im)[::2, ::2])),
            patch.object(pg.student, "response", return_value=logits),
        ):
            empty = np.zeros((80, 40), bool)
            self.assertIs(gap.revise(im, empty), empty)
            prior = empty.copy()
            prior[:1] = True
            self.assertIs(gap.revise(im, prior), prior)
            prior[:, 1:] = False
            revised = gap.revise(im, prior)
            self.assertEqual(revised.shape, prior.shape)
            self.assertEqual(revised.sum(), 96)

    def test_replay_checks_unextended_area(self):
        rows = {"a": {k: (60, [[0, k]]) for k in (0, 5, 10)}}
        values = {
            "raw": {k: [60, 10, 20] for k in rows["a"]},
            "learned": {k: [60, 25, 40] for k in rows["a"]},
        }
        with patch(
            "normal_parts.live_composition_check.read",
            return_value={"42": {"a": values}},
        ):
            new = gap_rows(rows, 42)
            self.assertEqual([x[-1][-1][1] for x in new["a"].values()], [0, 40, 10])
            values["raw"][5] = [60, 21, 20]
            with self.assertRaises(ValueError):
                gap_rows(rows, 42)
