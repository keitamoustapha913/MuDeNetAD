import unittest

import numpy as np
import torch

from normal_parts.context import ContextNet
from normal_parts.detector import divided_evidence
from normal_parts.relative import interior, rotated_frame, stable_frame


class EvidenceTests(unittest.TestCase):
    def test_majority_blocks_reinterpretation(self):
        split = np.array([[0, 1, 1, 0, 1], [1, 0, 0, 1, 1], [1, 1, 1, 1, 0]])
        self.assertTrue(divided_evidence(split))
        self.assertFalse(divided_evidence(split[:, :3]))

    def test_global_guess_does_not_read_global_observation(self):
        torch.manual_seed(42)
        context = ContextNet(3, 3)
        codes = np.eye(3)
        original = context.expected_variant(codes)
        codes[0] = [10, -20, 30]
        self.assertEqual(context.expected_variant(codes), original)

    def test_interior_wins_over_larger_border_strip(self):
        variation = np.ones((80, 90), bool)
        variation[6:60, 10:80] = False
        variation[20:35, 30:54] = True
        active = interior(variation)
        self.assertEqual(active.sum(), 15 * 24)
        offset, size = stable_frame(variation, active)
        np.testing.assert_array_equal(offset, [0, -7])
        self.assertEqual(size, (70, 54))

    def test_rejects_empty_or_unrelated_frames(self):
        variation = np.ones((40, 60), bool)
        active = np.zeros_like(variation)
        active[4:8, 5:7] = True
        self.assertIsNone(stable_frame(variation, active))
        variation[15:30, 15:35] = False
        self.assertIsNone(stable_frame(variation, active))

    def test_rotation_transforms_offset_and_extent(self):
        expected = np.zeros((90, 80), bool)
        expected[10, 12] = True
        frame = (np.array([8.0, 0.0]), (16.0, 10.0))
        mask = rotated_frame(frame, (40, 40), 90, expected)
        y, x = np.where(mask)
        self.assertEqual((x.mean(), y.mean()), (40, 32))
        self.assertEqual((np.ptp(x), np.ptp(y)), (10, 16))
        self.assertFalse(mask[10, 12])
        self.assertTrue(rotated_frame(frame, (40, 40), 45, expected)[10, 12])

    def test_transformed_frame_clips_at_edges(self):
        mask = rotated_frame(
            (np.array([0.0, 0.0]), (10.0, 10.0)), (0, 0), 270, np.zeros((20, 20), bool)
        )
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[-1].any())
