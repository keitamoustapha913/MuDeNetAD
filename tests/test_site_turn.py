import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_turn import choose, inspect
from normal_parts.site_turn_results import apply


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([[0.4, 0.8, 1, 0, 0], [0.6, 0.9, 2, 1, 1]])
        self.score = [0.5, 0.6, 3, 0, 0]

    def test_require_both_changes(self):
        self.assertEqual(choose(self.ref, self.score), "normal_turn")
        self.assertIsNone(choose(self.ref, [0.5, 0.8, 3, 0, 0]))
        self.assertIsNone(choose(self.ref, [0.5, 0.6, 2, 0, 0]))

    def test_replay_preserves_half_turn(self):
        rows = {"group": {"image": [20, 2, 5]}}
        b = {"group": {"keys": ["image"], "scores": [*self.ref, self.score], "n": 2}}
        opts = {"normal_reverse": [19, 21], "relative_reverse": [19, 21]}
        r = {
            "group": {
                "alternative": {
                    "limits": {"minimum": [0.5], "gain": [0]},
                    "images": {"image": [20, opts]},
                }
            }
        }
        self.assertEqual(apply(rows, b, r), rows)
        opts.update(normal_turn=[17, 20], relative_turn=[18, 21])
        self.assertEqual(apply(rows, b, r)["group"]["image"], [20, 17, 20])
        b["group"]["scores"][1][1] = np.nan
        with self.assertRaises(ValueError):
            apply(rows, b, r)

    @patch("normal_parts.site_print.describe", return_value=np.zeros(2))
    @patch("normal_parts.site_print.train_bank")
    @patch("normal_parts.site_print.learn")
    @patch("normal_parts.site_print.predict")
    @patch("normal_parts.site_turn.Spin.learn")
    def test_live_rotation_then_print_fallback(
        self, spin, predict, learn, bank, describe
    ):
        im = np.zeros((20, 20, 3), np.uint8)
        mask = np.arange(400).reshape(20, 20) < 10
        old = np.zeros_like(mask)
        learn.return_value.limits = {"0": [0.7, 20, 1]}
        learn.return_value.predict.return_value = [[1, 3, 1]], mask
        predict.side_effect = [
            (self.ref, None),
            (np.array([self.score]), None),
            (self.ref, None),
        ]
        rotated = ~mask
        spin.return_value.masks.return_value = {"normal_turn": rotated}
        a, b = inspect([im], [im, im], [im, im], [old, old], 42)
        self.assertIs(a, rotated)
        self.assertIs(b, mask)
        spin.return_value.masks.assert_called_once()
