import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_dark_detail import DarkDetail, outline, patches


class DarkDetailTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((96, 128, 3), 220, "uint8")
        self.image[42:50, 60:68] = 15
        self.empty = np.zeros(self.image.shape[:2], bool)

    def test_isolated_patch_stays_separate(self):
        self.image[52:54, 60:62] = 15
        row = max(patches(self.image), key=lambda r: r[3])
        mask = outline(self.image, row)
        self.assertEqual(mask.sum(), 64)
        self.assertTrue(mask[42:50, 60:68].all())

    def test_constant_training_set_disables_check(self):
        self.assertIsNone(DarkDetail.learn([self.image * 0] * 5, [], 42))

    def test_prior_is_preserved(self):
        prior = ~self.empty
        model = DarkDetail(None, None, None)
        for mask in model.options(self.image, prior):
            self.assertIs(mask, prior)

    def test_fit_and_replay(self):
        train = [np.roll(self.image, i, axis=1) for i in range(10)]
        before = torch.get_rng_state()
        model = DarkDetail.learn(train, [self.image], 7)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(np.all(model.limits > 0))
        for mask in model.options(self.image * 0, self.empty):
            self.assertFalse(mask.any())

    def test_agreement_requires_same_patch(self):
        model = DarkDetail(None, unittest.mock.Mock(), np.ones(2))
        model.tree.query.return_value = (np.ones((2, 3)), None)
        rows = [patches(self.image)[0]] * 2
        with (
            patch("normal_parts.site_dark_detail.patches", return_value=rows),
            patch(
                "normal_parts.site_dark_detail.scores",
                return_value=np.array([[2.0, 0.7], [0.9, 1.2]]),
            ),
        ):
            a, b, c = model.options(self.image, self.empty)
        self.assertTrue(a.any() and b.any())
        self.assertFalse(c.any())
