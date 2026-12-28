import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_chroma import Chroma, chroma, connected, proposals


class ChromaTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((120, 120, 3), 100, "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.model = Chroma(None, SimpleNamespace(limits={"peaks": [1, 1, 1]}), 5)
        self.masks = []
        for r in (4, 8, 12):
            m = self.empty.copy()
            m[60 - r : 60 + r, 60 - r : 60 + r] = True
            self.masks.append(m)
        self.fields = [m.astype("f") * 7 for m in self.masks]

    def test_neutral_input_and_channel_shift(self):
        self.assertFalse(chroma(self.im).any())
        self.im[:, :, 2] += 16
        np.testing.assert_equal(chroma(self.im)[2], np.ones((60, 60)))

    def test_require_all_scales(self):
        self.fields[0] /= 7
        self.assertIsNone(proposals(self.fields, [1, 1, 1]))

    def test_reject_detached_neural_region(self):
        prob = self.masks[0].astype("f")
        prob[10:30, 10:30] = 1
        np.testing.assert_equal(connected(prob, self.masks[1]), self.masks[0])

    def test_strong_evidence_bounds_network_expansion(self):
        result = self.model.review(
            self.empty, self.fields, self.masks, self.masks[-1].astype("f")
        )
        np.testing.assert_equal(result[-2], self.masks[0])
        np.testing.assert_equal(result[-1], self.masks[1])

    def test_preserve_existing_agreement(self):
        prior = self.masks[1]
        result = self.model.review(
            prior, self.fields, self.masks, self.empty.astype("f")
        )
        np.testing.assert_equal(result[-2], prior)
        np.testing.assert_equal(result[-1], prior)

    def test_weak_colors_preserve_small_prior(self):
        prior = self.empty.copy()
        prior[0, 0] = True
        self.fields[0] /= 2
        for m in self.model.review(
            prior, self.fields, self.masks, self.empty.astype("f")
        ):
            np.testing.assert_equal(m, prior)

    def test_skip_missing_inventory_and_large_warnings(self):
        self.assertIsNone(Chroma.learn(None, [self.im], [self.im], 7))
        for m in self.model.options(self.im, ~self.empty):
            self.assertTrue(m.all())
