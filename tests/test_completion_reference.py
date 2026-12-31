import unittest
from unittest.mock import Mock

import numpy as np
import torch

from completion_net import proposals


class ReferenceTests(unittest.TestCase):
    def test_strictly_greater_than_reference(self):
        image = np.zeros((80, 80, 3), "B")
        m = np.zeros((80, 80), bool)
        m[35:45, 35:45] = True
        net = Mock()
        logits = torch.full((1, 1, 40, 40), 2.0)
        net.side_effect = [logits, torch.cat([-logits, -logits, logits])]
        out = proposals(net, image, m, references=[image] * 3)
        self.assertGreater(out["half"].sum(), m.sum())
        np.testing.assert_array_equal(out["median"], out["half"])
        np.testing.assert_array_equal(out["maximum"], m)

    def test_mismatch_and_skipped_masks(self):
        im = np.zeros((80, 80, 3), "B")
        net = Mock()
        mask = np.zeros(im.shape[:2], bool)
        with self.assertRaisesRegex(ValueError, "grid"):
            proposals(net, im, mask, references=[im[:40]])
        out = proposals(net, im, mask, references=[im])
        self.assertEqual(set(out), {"dilate", "half", "strict", "median", "maximum"})
        self.assertTrue(all(v is mask for v in out.values()))
        net.assert_not_called()
