import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_border as border


class BorderTest(unittest.TestCase):
    def setUp(self):
        self.fp = SimpleNamespace(center=np.zeros(3), radius=4)
        self.image = np.zeros((340, 420, 3), "B")
        self.image[30:-30, 40:-40] = 160
        self.cut = self.image.copy()
        self.cut[30:57, 190:222] = 0
        self.empty = np.zeros(self.image.shape[:2], bool)

    def test_scans_every_side_after_rotation(self):
        for turns in range(4):
            rows, ok = border.profiles(np.rot90(self.cut, turns), self.fp)
            self.assertTrue(ok)
            peak, k, i, w = border.bend(rows)
            self.assertEqual(k, (-turns) % 4)
            self.assertGreater(peak, 20)
            self.assertLess(i + w, len(rows[k][1]))

    def test_rejects_empty_and_clipped_examples(self):
        self.assertEqual(border.profiles(self.image * 0, self.fp), ([], False))
        self.assertFalse(border.profiles(self.image[40:], self.fp)[1])
        self.assertIsNone(border.Border.learn([], [], 7))

    def test_profile_invariant_to_translation(self):
        z = np.sin(np.arange(340) / 9) * 10 + 60
        np.testing.assert_allclose(
            border.edgeinput(z), border.edgeinput(z + 18), atol=2e-6
        )

    def test_restores_only_connected_peak(self):
        row = border.profiles(self.cut, self.fp)[0][0]
        r = np.zeros_like(row[2])
        r[(row[1] >= 190) & (row[1] < 222)] = 26
        r[40:52] = 9
        m = border.restore(self.empty.shape, row, r)
        self.assertTrue(m[43, 205])
        self.assertFalse(m[43, 120])
        self.assertFalse(m[72, 205])

    def test_merge_requires_overlap_with_prior(self):
        old = self.empty.copy()
        old[:10, :10] = True
        self.assertIs(border.merge(old, ~old), old)
        added = self.empty.copy()
        added[:20, :20] = True
        self.assertTrue(np.array_equal(border.merge(old, added), added))
        self.assertEqual(old.sum(), 100)

    def test_neural_and_bend_must_agree(self):
        model = border.Border(self.fp, None, 1, 10, 12)
        rows, _ = border.profiles(self.cut, self.fp)
        with patch.object(border, "edgepred") as predict:
            for k in (0, 1):
                r = np.zeros_like(rows[k][2])
                r[130:162] = 26
                predict.return_value = (26, k, 190, r)
                choices = model.options(self.cut, self.empty)
                self.assertTrue(choices["neural"].any())
                self.assertTrue(choices["bend"].any())
                self.assertEqual(choices["complete"].any(), k == 0)
            model.threshold = 26
            self.assertFalse(model.options(self.cut, self.empty)["neural"].any())

    def test_repeatable_training_preserves_rng(self):
        rows, _ = border.profiles(self.image, self.fp)
        state = torch.get_rng_state()
        a, b = [border.edgepred(border.edgetrain([rows], 7), rows) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a[3], b[3])
