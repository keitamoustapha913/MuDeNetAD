import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_dense_flank as flank


class FlankTests(unittest.TestCase):
    def setUp(self):
        self.blank = np.zeros((80, 200), bool)
        self.old = self.blank.copy()
        self.old[0, 0] = True

    def test_existing_warning_survives_without_model_calls(self):
        check = Mock()
        outputs = flank.compare(check, [[]], [self.old])
        check.context.decide.assert_not_called()
        check.decide.assert_not_called()
        self.assertTrue(all(out[0] is self.old for out in outputs.values()))

    def test_missing_model_abstains(self):
        outputs = flank.compare(None, [[], []], [self.old, self.blank])
        self.assertTrue(all(out[1] is self.blank for out in outputs.values()))

    def test_score_alone_cannot_trigger_refinement(self):
        check = Mock()
        proposals = dict.fromkeys(flank.context.MODES, self.blank)
        proposals["score"] = self.old
        check.context.decide.return_value = proposals
        outputs = flank.compare(check, [[]], [self.blank])
        check.decide.assert_not_called()
        self.assertIs(outputs["score"][0], self.old)
        self.assertIs(outputs["calibrated"][0], self.blank)

    def test_refined_outline_is_separate_from_first_warning(self):
        check = Mock()
        check.context.decide.return_value = dict.fromkeys(flank.context.MODES, self.old)
        new = self.old.copy()
        new[1, 2] = True
        check.decide.return_value = {"default": self.old, "joint": new}
        outputs = flank.compare(check, [[]], [self.blank])
        self.assertIs(outputs["joint"][0], self.old)
        self.assertIs(outputs["calibrated"][0], new)

    def test_alignment_preserves_origin_and_assigns_lengths(self):
        image = np.arange(200 * 200, dtype="B").reshape(200, 200)
        poses = np.array([[0.9, 0, 20, 50], [0.8, 90, 90, 20]])
        with patch.object(flank.pre, "whole", side_effect=lambda im, p, e, ref: p):
            rows = flank.parts(image, poses, [94, 155], [100, 152], None)
        self.assertEqual([e for p, e in rows], [100, 152])
        self.assertEqual(rows[0][0].crop.shape, (33, 184))
        self.assertEqual(rows[0][0].crop[16, 17], image[50, 21])
        self.assertEqual(rows[1][0].crop[16, 17], image[21, 90])

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            flank.parts(None, [], [100], [100, 152], None)
