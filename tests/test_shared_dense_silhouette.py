import unittest

import numpy as np
import torch

from normal_parts.shared_dense_silhouette import examples, extend, options, reference


class SilhouetteTests(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((64, 64), bool)
        self.prior[5, 5] = True
        self.loss = np.zeros_like(self.prior)
        self.loss[30:34, 30:34] = True
        self.prob = np.zeros((64, 64), "f")
        self.prob[32:40, 32:40] = 1
        self.prob[:10, :10] = 1

    def test_only_connected_extensions(self):
        mask = extend(self.loss, self.prob)
        self.assertTrue(mask[39, 39])
        self.assertTrue(mask[30, 30])
        self.assertFalse(mask[5, 5])

    def test_strong_loss_can_replace_unrelated_prior(self):
        masks = dict(options(self.prior, self.loss, self.loss, self.prob, 1))
        self.assertTrue(masks["union"][5, 5])
        self.assertFalse(masks["connected"][5, 5])
        self.assertTrue(masks["connected"][39, 39])

    def test_weak_edge_only_fills_empty_predictions(self):
        empty = np.zeros_like(self.loss)
        for old, expected in [(self.prior, self.prior), (empty, self.loss)]:
            masks = dict(options(old, empty, self.loss, self.prob, 1))
            np.testing.assert_array_equal(masks["profile"], expected)
            self.assertTrue(masks["connected"][5, 5] == old[5, 5])

    def test_simulated_cut_recovers_original_support(self):
        x = np.zeros((1, 64, 64), "f")
        x[:, 10:54, 10:54] = 1
        ref = reference(x)
        batch, removed = examples(x, ref, 7, count=32)
        self.assertTrue(removed.any())
        torch.testing.assert_close(batch[:, :1] + removed, batch[:, 1:2])
