import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_transition as transition


class TransitionTest(unittest.TestCase):
    def test_codes_do_not_collide_at_channel_extremes(self):
        images = [
            np.full((12, 12, 3), [b, g, r], "B")
            for b in (0, 255)
            for g in (0, 255)
            for r in (0, 255)
        ]
        codes = {int(transition.codes(im)[0, 0]) for im in images}
        self.assertEqual(len(codes), 8)
        self.assertTrue(min(codes) >= 0 and max(codes) < 2048)

    def test_counts_are_symmetric_and_rare_neighbors_score_higher(self):
        im = np.full((48, 48, 3), 20, "B")
        bank = transition.learn([im])
        self.assertTrue(np.array_equal(bank, bank.T))
        limits = transition.calibrate([im, im], [im], bank)
        self.assertFalse(transition.candidate(transition.response(im, bank), limits))
        edited = im.copy()
        edited[20:28, 20:28] = 200
        z = transition.response(edited, bank)
        self.assertTrue(transition.candidate(z, limits))
        self.assertTrue(transition.outline(z, im.shape[:2])[20:28, 20:28].any())

    def test_shared_fit_and_disjoint_transfer_folds(self):
        rows = [(False, False, 0, 4, 0), (False, True, 2, 4, 2)]
        previous = {r: {42: {"peak_context": rows}} for r in range(5)}
        groups = {42: {r: r for r in previous}}
        z = np.ones((4, 4), "f")
        gt = np.eye(4, dtype=bool)
        proposals = {(r, i): (z, gt) for r in range(5) for i in (0, 1)}
        with patch.object(transition, "convfit", return_value=None) as fit:
            result = transition.evaluate(previous, proposals, groups)
        self.assertEqual(
            [x.args[0] for x in fit.call_args_list], [list(range(5)), [1, 3], [0, 2, 4]]
        )
        for r in previous:
            self.assertEqual(result[r][42]["shared_transition"][1], rows[1])
            self.assertEqual(result[r][42]["peak_context"], rows)
