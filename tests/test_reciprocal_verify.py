import unittest

import numpy as np
import torch

from normal_parts import reciprocal_verify as verify
from normal_parts.reciprocal_verify_check import probes


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((24, 2, 6))
        self.frames[:, :, 4] = 1
        self.frames[:, :, 1] = np.tile(np.arange(4), 6)[:, None]
        self.colors = np.ones((24, 3))

    def test_target_attachment_and_height_are_hidden(self):
        x, y = verify.examples(self.frames, self.colors, 4)
        self.frames[:, 0, 4] += 1
        self.frames[:, 0, 1] += 5
        after, changed = verify.examples(self.frames, self.colors, 4)
        np.testing.assert_array_equal(x[:, 0], after[:, 0])
        self.assertFalse(np.array_equal(x[:, 1], after[:, 1]))
        self.assertTrue((y[:, 0] != changed[:, 0]).all())

    def test_abstain_when_healthy_measurements_unavailable(self):
        self.frames[18, 1] = np.nan
        self.assertEqual(verify.compatible(self.frames, self.colors, 4, 16, 20, 7), {})

    def test_calibration_excludes_test_and_unknowns_are_never_cleared(self):
        self.frames[21, 0, 1] += 100
        self.frames[22, 1] = np.nan
        before = torch.get_rng_state()
        results = verify.compatible(self.frames, self.colors, 4, 16, 20, 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(set(results), {"linear", "neural"})
        for accepted in results.values():
            self.assertTrue(accepted[0])
            self.assertFalse(accepted[1])
            self.assertFalse(accepted[2])

    def test_review_only_removes_unresolved_accepted_pairs(self):
        incoming = [np.ones((2, 3)) for _ in range(3)]
        maps = verify.review(
            incoming, np.array([True, False, True]), np.array([True, True, False])
        )
        self.assertFalse(maps[0].any())
        self.assertTrue(maps[1].all() and maps[2].all())
        self.assertTrue(incoming[0].all())

    def test_counterfactuals_do_not_change_fitting_examples(self):
        self.colors[:, 0] = np.arange(24)
        frames, colors = probes(self.frames, self.colors, 20, 4)
        np.testing.assert_array_equal(frames[:24], self.frames)
        np.testing.assert_array_equal(colors[:24], self.colors)
        self.assertTrue((frames[24:28, 0, 1] > self.frames[20:, 0, 1]).all())
        np.testing.assert_array_equal(
            frames[28:32, 1], np.roll(self.frames[20:, 1], 1, axis=0)
        )
        np.testing.assert_array_equal(colors[-4:], np.roll(self.colors[20:], 1, axis=0))
