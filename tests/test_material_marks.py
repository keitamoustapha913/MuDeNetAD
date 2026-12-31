import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.material_marks import Marks, best_pair, outline, restore, scan


class MarkTests(unittest.TestCase):
    def test_no_candidates_on_blank_field(self):
        area = np.ones((80, 80), bool)
        im = np.zeros((80, 80, 3), "B")
        self.assertEqual(scan(im, area, 2, 0), [])
        self.assertIsNone(Marks.fit([im], [im], 7))
        self.assertEqual(best_pair([], None), (0.0, ()))

    def test_alignment_is_relative_to_both_marks(self):
        hits = [
            ((10, 20, 0), None),
            ((35, 20, 0), None),
            ((65, 20, np.pi / 2), None),
            ((13, 20, 0), None),
        ]
        with patch(
            "normal_parts.material_marks.ratings",
            return_value=np.array([3.0, 4.0, 9.0, 2.0]),
        ):
            score, pair = best_pair(hits, None)
            self.assertGreater(score, 0.9)
            self.assertEqual(pair, tuple(hits[:2]))

    def test_outline_follows_learned_color_axis(self):
        p = np.zeros((33, 21, 3), "B")
        p[:, :, 1] = 180
        p[11:22, 8:13, 1] = 40
        p[:3, :, 1] = 40
        for angle in [0, np.pi / 2]:
            mask = outline(p, (40, 35, angle), (80, 80), 1, 0)
            self.assertTrue(mask[35, 40])
            self.assertTrue(mask[39, 40] if angle else mask[35, 44])
            self.assertFalse(mask[49, 40] if angle else mask[35, 54])
        self.assertFalse(restore(np.zeros((33, 21)), (40, 35, 0), (80, 80)).any())

    def test_preserve_existing_warning_and_require_strict_improvement(self):
        area = np.ones((80, 80), bool)
        m = Marks(area, 2, 0, None, 0.5)
        im = np.zeros((80, 80, 3), "B")
        with patch(
            "normal_parts.material_marks.best_pair", return_value=(0.5, ())
        ) as pair:
            self.assertIs(m.fill(im, area), area)
            pair.assert_not_called()
            self.assertIsNone(m.propose(im))
