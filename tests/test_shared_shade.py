import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_shade as shade


class ShadeTest(unittest.TestCase):
    def setUp(self):
        self.im = np.full((140, 180, 3), 100, "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.xy = np.argwhere(np.ones((10, 10), bool)) + 48
        self.group = (100, 500.0, self.xy)

    def test_equal_brightness_different_hue(self):
        tinted = self.im.copy()
        tinted[:] = [80, 140, 80]
        a, b = [shade.bins(x) for x in (self.im, tinted)]
        np.testing.assert_array_equal(a // 128**2, b // 128**2)
        self.assertTrue((a != b).all())
        ref = shade.reference([self.im])
        self.assertFalse(shade.groups(self.im, ref))
        self.assertGreater(shade.groups(tinted, ref)[0][1], 0)

    def test_tints_are_local_and_repeatable(self):
        a, b = [shade.tint(self.im, np.random.default_rng(42)) for _ in range(2)]
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1] > 0, (a[0] != self.im).any(2))
        self.assertTrue((self.im == 100).all())

    def test_translation_invariant_group_features(self):
        a = shade.features(self.group, self.im)
        b = shade.features((100, 500.0, self.xy + 20), self.im)
        self.assertEqual(len(a), 10)
        np.testing.assert_allclose(a, b)
        self.assertTrue(np.isfinite(a).all())

    def test_extension_preserves_unrelated_prior(self):
        plain = shade.extend(self.empty, self.group)
        weak = shade.extend(self.empty, (100, 220.0, self.xy))
        self.assertGreater(weak.sum(), plain.sum())
        self.assertFalse(self.empty.any())
        prior = self.empty.copy()
        prior[0, 0] = True
        self.assertIs(shade.extend(prior, self.group), prior)
        prior[50:54, 50:54] = True
        result = shade.extend(prior, self.group)
        self.assertTrue(result[0, 0] and result[56, 56])
        self.assertFalse(prior[56, 56])

    def test_margin_rejects_glare(self):
        model = shade.Shade(None, np.ones(self.empty.shape), 1, None, 0, np.zeros(2))
        with patch.object(shade, "groups", return_value=[self.group]):
            self.assertEqual(model.rank(self.im), ((0.0, None), (0.0, None)))

    def test_strict_limits_and_neural_priority(self):
        model = shade.Shade(None, None, 0, None, 0, np.array([20.0, 10.0]))
        second = (100, 500.0, self.xy + 40)
        with patch.object(model, "rank") as rank:
            rank.return_value = ((21, self.group), (10, second))
            self.assertTrue(model.options(self.im, self.empty)["complete"][51, 51])
            rank.return_value = ((21, self.group), (11, second))
            options = model.options(self.im, self.empty)
            self.assertTrue(options["raw"][51, 51])
            self.assertTrue(options["complete"][91, 91])
            self.assertFalse(options["complete"][51, 51])

    def test_training_preserves_rng(self):
        data = torch.eye(10), torch.arange(10).float() % 2
        state = torch.get_rng_state()
        a, b = [shade.train(data, 7)(data[0]) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(a, b))

    def test_no_training_without_support(self):
        self.assertIsNone(shade.Shade.learn(None, [self.im], [self.im], 42))
        self.assertIsNone(shade.samples([self.im, self.im], 7))
