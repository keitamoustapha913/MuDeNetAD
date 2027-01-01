import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_recast import (
    Inspector,
    Material,
    extension,
    match,
    pose,
    proposal,
    templates,
)


class TestRecast(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((80, 80, 3), "B")
        self.r = np.s_[0:40, 0:40]
        self.parts = SimpleNamespace(typical=100, threshold=40)
        self.model = SimpleNamespace(
            parts=self.parts, boxes=[self.r], bg=np.zeros((64, 64, 3), "f")
        )
        self.prior = np.zeros((80, 80), bool)

    def test_require_intact_foreground_and_prefer_broad_support(self):
        logits = torch.full((1, 1, 64, 64), -15.0)
        self.model.net = Mock(return_value=logits)
        logits[0, 0, 20:43, 30:32] = 15.0
        self.assertEqual(proposal(self.model, self.im)[0], 0)
        self.im[1:11, 1:11, 2] = 200
        narrow = proposal(self.model, self.im)[0]
        logits[0, 0, 20:43, 20:43] = 15.0
        broad = proposal(self.model, self.im)[0]
        self.assertGreater(broad, 10)
        self.assertLess(narrow, 1)

    @patch("normal_parts.shared_recast.proposal")
    def test_exceed_healthy_limit_and_keep_old_pixels(self, propose):
        field = np.zeros((40, 40))
        field[20:32, 20:32] = 0.9
        self.prior[60, 60] = True
        obj = Material(self.model, 2, None, None, [])
        propose.return_value = (2, self.r, field)
        self.assertIs(obj.options(self.im, self.prior)["complete"], self.prior)
        propose.return_value = (3, self.r, field)
        out = obj.options(self.im, self.prior)
        self.assertEqual(out["complete"].sum(), 145)
        self.assertEqual(self.prior.sum(), 1)
        self.assertIs(out["shape"], self.prior)

    def test_registered_template_preserves_bank(self):
        body = np.zeros((17, 17), "f")
        body[6:11, 4:13] = 1
        self.parts.body = body
        bank = templates(self.parts)
        mat = bank[0][1].copy()
        self.assertEqual(match(self.prior, bank, 180), [])
        mask = (
            cv.warpAffine(body, np.array([[2.0, 0, 16], [0, 2.0, 18]]), (80, 80)) > 0.4
        )
        opts = match(mask, bank, 180)
        self.assertGreater(max(s for s, _ in opts), 0.85)
        np.testing.assert_array_equal(mat, bank[0][1])

    def test_extension_selects_the_correct_end(self):
        left = np.array([[-1.0, 0, 40], [0, 1, 0]])
        right = np.array([[1.0, 0, 0], [0, 1, 0]])
        self.im[30, 22:39, 2] = 160
        chosen, _, strength, _ = pose([(0.9, left), (0.9, right)], self.im, 30, 22, 36)
        np.testing.assert_array_equal(chosen, right)
        self.assertEqual(strength, 1)
        mask = extension(self.im, chosen, 30, 22, 36)
        self.assertTrue(mask[30, 32])
        self.assertFalse(mask[30, 10])

    def test_unsupported_collection(self):
        self.assertIsNone(Material.learn(None, [], []))
        base = Mock()
        base.predict.return_value = self.prior
        self.assertIs(Inspector(base, None).predict(self.im), self.prior)
