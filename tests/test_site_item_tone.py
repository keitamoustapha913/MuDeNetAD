import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_item_tone as review


class ItemToneTests(unittest.TestCase):
    def test_context_is_local_to_each_item_and_excludes_edges(self):
        support = review.density.SUPPORT
        x = np.zeros((2, 2, support.sum(), 18), "f")
        x[..., 0] = np.arange(4).reshape(2, 2, 1) * 64
        x[:, :, review.density.DISTANCE[support] > 10, 0] = 12345
        c = review.conditions(x)
        torch.testing.assert_close(
            c[:, :, 3], torch.arange(4.0).reshape(4, 1).expand(-1, len(c[0]))
        )
        torch.testing.assert_close(c[0, :, :3], c[-1, :, :3])

    def test_joint_alarm_requires_evidence_at_the_same_position(self):
        x = np.zeros((1, 26, 26), "f")
        x[0, 12, 12] = 2
        y = np.roll(x, 2, axis=1)
        args = np.array([[60, 60]]), 64, (120, 120)
        raw, joint = review.compare(x, y, *args)
        self.assertTrue(raw.any())
        self.assertIsNone(joint)
        _, same = review.compare(x, x, *args)
        np.testing.assert_array_equal(raw, same)
        self.assertEqual(review.compare(-x, -x, *args), (None, None))

    def test_no_layout_leaves_prior_masks_untouched(self):
        with (
            patch.object(review, "load_normals", return_value=[]),
            patch.object(review.sets, "discover", return_value=None),
        ):
            self.assertEqual(list(review.inspect(Path("."), [], [], 42)), [])
