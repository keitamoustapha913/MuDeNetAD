import unittest

import numpy as np
import torch

from normal_parts.mould import (
    candidates,
    outline,
    patches,
    practice,
    predict,
    reference,
    select,
)
from normal_parts.mould_results import replay


class MouldTests(unittest.TestCase):
    def test_patch_padding_keeps_center(self):
        image = np.arange(100, dtype="f").reshape(10, 10)
        batch = patches((image, image), image, np.array([[0, 0], [9, 9]]))
        self.assertEqual(batch.shape, (2, 3, 32, 32))
        self.assertEqual(batch[1, 0, 16, 16], 99)
        self.assertEqual(batch[0, 0, 0, 0], 0)

    def test_disrupt_only_observation(self):
        x = torch.full((8, 3, 32, 32), 200.0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            other = practice(x)
        torch.testing.assert_close(x[:, 1:], other[:, 1:])
        self.assertTrue((other[:, 0].amin((1, 2)) < 200).all())

    def test_stable_region_and_outline(self):
        good = np.full((64, 64, 3), 220, np.uint8)
        ref = reference([good, good])
        self.assertEqual(len(candidates(ref, ref[0])[0]), 0)
        damaged = good.copy()
        damaged[22:35, 18:33] = 10
        damaged[50:56, 20:33] = 30
        mask = outline(ref, damaged, (29, 22))
        self.assertEqual(mask.sum(), 13 * 15)
        self.assertFalse(mask[51, 24])
        self.assertIs(predict(None, None, None, None, mask), mask)

    def test_same_patch_must_pass_both_limits(self):
        x = np.array([[8, 1], [1, 8], [2, 2]])
        self.assertIsNone(select(x, np.array([2, 2])))
        self.assertEqual(select(x, np.array([2, 2]), "neural"), 1)
        self.assertEqual(select(x, np.array([2, 2]), "contrast"), 0)
        self.assertEqual(select(x, np.ones(2)), 2)

    def test_margin_rejects_small_exceedance(self):
        scores = np.array([[10, 4], [5, 6]])
        cut = np.array([4, 4])
        self.assertEqual(select(scores, cut), 1)
        self.assertIsNone(select(scores, cut, margin=0.25))

    def test_replay_validates_same_candidates(self):
        rows = {"a": {"x": [10, 0, 0], "y": [10, 3, 4]}}
        opts = {k: [6, 8] for k in ("both", "neural", "contrast")}
        rec = {
            "a": {"cut": [2, 2], "images": {k: [10, [[5, 4]], opts] for k in rows["a"]}}
        }
        self.assertEqual(replay(rows, rec)["a"], {"x": [10, 6, 8], "y": [10, 3, 4]})
        del opts["both"]
        with self.assertRaises(ValueError):
            replay(rows, rec)
