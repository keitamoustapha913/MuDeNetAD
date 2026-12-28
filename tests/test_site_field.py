import unittest

import numpy as np
import torch

from normal_parts.site_field import (
    Field,
    extend,
    fit,
    lengths,
    predict,
    profile,
    proposal,
)


class TestField(unittest.TestCase):
    def setUp(self):
        self.outer = np.zeros((140, 30), bool)
        self.outer[30:110, 4:26] = True
        self.core = self.outer.copy()
        self.core[55:60] = False
        self.band, self.ends = extend(self.core, self.outer)
        self.score = np.zeros(140)
        self.limit = np.full(4, 9)

    def test_inward_and_outward(self):
        self.score[30:50] = 1
        self.score[119:135] = 1
        np.testing.assert_array_equal(lengths(self.score, self.ends), [20, 0, 0, 16])
        mask = proposal(self.score, self.ends, self.limit, self.outer, self.band)
        self.assertTrue(mask[30:50, 4:26].all())
        self.assertTrue(mask[119:135, 4:26].all())
        self.assertFalse(mask[50:110].any())
        self.assertFalse(mask[:, :4].any())

    def test_edges_and_normal_variation(self):
        self.score[:] = 1
        np.testing.assert_array_equal(lengths(self.score, (0, 139)), [140, 0, 140, 0])
        self.assertIsNone(
            proposal(self.score, self.ends, self.limit, self.outer, self.band)
        )
        self.score[:] = 0
        self.score[30:39] = 1
        self.assertIsNone(
            proposal(self.score, self.ends, self.limit, self.outer, self.band)
        )
        self.assertIsNone(extend(self.outer[:35], self.outer[:35]))

    def test_shared_coordinates(self):
        f = Field()
        f.horizontal = True
        np.testing.assert_array_equal(f.orient(f.orient(self.band)), self.band)
        self.assertIsNone(Field.learn(None, None, None, 42))

    def test_masked_profile(self):
        z = np.zeros((*self.outer.shape, 3), dtype="f")
        im = z.copy()
        im[~self.core] = 200
        im[self.core] = 30
        x = profile(im, z, z, self.core)
        self.assertTrue((x[55:60] == 0).all())
        np.testing.assert_allclose(x[30], [1] * 6 + [6] * 6)

    def test_synthetic_shift_and_rng(self):
        x = np.zeros((3, 4, 12), dtype="f")
        before = torch.get_rng_state()
        net = fit(x, 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertLess(predict(net, x).mean(), predict(net, x + 1).mean())

    def test_preserve_tracked_component(self):
        from unittest.mock import Mock

        f = Field()
        f.tracks = Mock()
        f.outer = self.outer
        f.band = self.band
        f.ends = self.ends
        f.horizontal = False
        f.limit = [self.limit] * 2
        self.score[30:50] = 1
        f.evaluate = Mock(return_value=([self.score] * 2, (0, 0)))
        prior = self.outer.copy()
        f.tracks.options.return_value = {"clear": prior.copy()}
        outputs = f.options(None, prior)
        self.assertEqual(len(outputs), len(f.names))
        self.assertLess(outputs[-2].sum(), prior.sum())
        self.assertIs(outputs[-1], prior)
        f.tracks.options.return_value = {}
        self.assertLess(f.options(None, prior)[-1].sum(), prior.sum())
